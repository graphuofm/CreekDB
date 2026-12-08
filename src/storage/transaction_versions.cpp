// System versioning (guide/10 TD-06, TU-06, TK-03, TE-02). A system-versioned table keeps the current
// version of every row in place, with hidden TX_FROM and TX_VERSION columns; each older version is
// one row of the table's history store (table_data.h, historyId), written at commit from the
// transaction's snapshot, which still holds the old values.
//
// History rows are backward deltas: a row stores only the columns that differ from the next newer
// version (MASK says which), and every historyAnchorInterval-th version of an entity is an anchor,
// the complete row. So a version is completed from the nearest newer row that stores each column,
// which is at most one anchor away, or else from the current row. Deleted rows keep their last
// values in the main table, so that end of the chain is always there.
//
// Everything is batched over all affected rows on the GPU.
#include <algorithm>
#include <chrono>
#include <set>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/strings/regex/regex_program.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>

#include "common/gpu.h"
#include "storage/column_util.h"
#include "storage/file_reader.h"
#include "storage/storage_manager.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/temporal_store.h"
#include "storage/value_column.h"
#include "storage/wal.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

const cudf::data_type BOOL8{cudf::type_id::BOOL8};
const cudf::data_type INT64{cudf::type_id::INT64};

const LogicalType& timeType() {
    static const LogicalType t(TypeID::TIMESTAMP);
    return t;
}

std::unique_ptr<cudf::scalar> timeScalar(int64_t micros) {
    auto col = valuesToColumn({Value::fixed(timeType(), micros)}, timeType());
    return cudf::get_element(col->view(), 0, gpu::stream(), mr());
}

std::unique_ptr<cudf::column> compareTime(const cudf::column_view& a, int64_t micros,
    cudf::binary_operator op) {
    auto s = timeScalar(micros);
    return cudf::binary_operation(a, *s, op, BOOL8, gpu::stream(), mr());
}

// True where the value is true; NULL counts as false.
std::unique_ptr<cudf::column> nullIsFalse(const cudf::column_view& mask) {
    cudf::numeric_scalar<bool> no(false, true, gpu::stream(), mr());
    return cudf::replace_nulls(mask, no, gpu::stream(), mr());
}

std::unique_ptr<cudf::column> logicalAnd(const cudf::column_view& a, const cudf::column_view& b) {
    return cudf::binary_operation(a, b, cudf::binary_operator::LOGICAL_AND, BOOL8, gpu::stream(), mr());
}

std::unique_ptr<cudf::column> logicalOr(const cudf::column_view& a, const cudf::column_view& b) {
    return cudf::binary_operation(a, b, cudf::binary_operator::LOGICAL_OR, BOOL8, gpu::stream(), mr());
}

std::unique_ptr<cudf::column> logicalNot(const cudf::column_view& a) {
    return cudf::unary_operation(a, cudf::unary_operator::NOT, gpu::stream(), mr());
}

bool isNested(const LogicalType& type) {
    return toCudfType(type).id() == cudf::type_id::STRUCT || toCudfType(type).id() == cudf::type_id::LIST;
}

// Whether every segment of the table has this column.
bool hasColumn(const TableData& table, property_id_t column) {
    return std::all_of(table.segments.begin(), table.segments.end(),
        [&](const auto& s) { return s->columns.count(column) > 0; });
}

// The bit of a property in MASK; 0 for ids past the mask (those are always stored).
int64_t maskBit(property_id_t property) {
    return property < 63 ? int64_t{1} << property : 0;
}

std::unique_ptr<cudf::column> concatTables(std::vector<std::unique_ptr<cudf::column>> parts) {
    std::vector<cudf::column_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    return views.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream(), mr());
}

// `values` at `map`, NULL where map[i] < 0.
std::unique_ptr<cudf::column> gatherOrNull(const cudf::column_view& values, const cudf::column_view& map) {
    auto t = cudf::gather(cudf::table_view({values}), map, cudf::out_of_bounds_policy::NULLIFY,
        cudf::negative_index_policy::NOT_ALLOWED, gpu::stream(), mr());
    return std::move(t->release()[0]);
}

} // namespace

// ---------------------------------------------------------------- what this transaction wrote

void Transaction::trackWrite(table_id_t table, property_id_t column, const cudf::column_view& sortedOffsets) {
    auto& t = entryOf(catalog(), table).temporal;
    if (!t.systemVersioning && !t.hasValidTime()) {
        return;
    }
    gpu::QueryMemoryScope stored(nullptr); // OPS-06, audit X-4: the transaction's, it may outlive the statement
    auto next = tracks_ ? std::make_shared<WriteTracks>(*tracks_) : std::make_shared<WriteTracks>();
    std::shared_ptr<const cudf::column> offsets = copyColumn(sortedOffsets);
    auto& track = (*next)[table];
    if (column == catalog::INVALID_PROPERTY_ID) {
        track.deleted.push_back(std::move(offsets));
    } else {
        track.updated[column].push_back(std::move(offsets));
    }
    tracks_ = std::move(next);
}

void Transaction::prepareCommit(int64_t commitTs) {
    if (state_ == snapshot_) {
        return;
    }
    checkTemporalConstraints();
    finishVersions(commitTs);
}

// ---------------------------------------------------------------- commit: TX_FROM and history

void Transaction::finishVersions(int64_t commitTs) {
    std::vector<table_id_t> ids;
    for (auto t : catalog().tables()) {
        if (!t->temporal.systemVersioning) {
            continue;
        }
        if (t->isNode()) {
            ids.push_back(t->id);
        } else {
            for (auto& c : t->connections) {
                ids.push_back(c.id);
            }
        }
    }
    for (auto id : ids) {
        finishVersions(id, commitTs);
    }
}

void Transaction::finishVersions(table_id_t table, int64_t commitTs) {
    auto curIt = state_->tables.find(table);
    if (curIt == state_->tables.end()) {
        return;
    }
    auto cur = curIt->second;
    auto oldIt = snapshot_->tables.find(table);
    std::shared_ptr<const TableData> old = oldIt == snapshot_->tables.end() ? nullptr : oldIt->second;
    if (cur == old) {
        return;
    }
    auto& entry = entryOf(catalog(), table);
    auto log2 = segmentSizeLog2();
    uint64_t oldOffsets = old ? old->numOffsets : 0;
    // Versioned already before this transaction (ALTER ... ADD SYSTEM VERSIONING: not yet).
    bool hadVersions = old && oldOffsets > 0 && hasColumn(*old, TX_FROM_COLUMN);

    // New versions of the main table: sorted offsets with their TX_VERSION (may be empty).
    std::vector<std::unique_ptr<cudf::column>> newOffsets;
    std::vector<std::unique_ptr<cudf::column>> newVersions;

    const WriteTrack* track = nullptr;
    if (tracks_) {
        auto it = tracks_->find(table);
        track = it == tracks_->end() ? nullptr : &it->second;
    }
    std::vector<cudf::column_view> touchedParts;
    if (track && hadVersions) {
        for (auto& [column, lists] : track->updated) {
            for (auto& l : lists) {
                touchedParts.push_back(l->view());
            }
        }
        for (auto& l : track->deleted) {
            touchedParts.push_back(l->view());
        }
    }
    if (!touchedParts.empty()) {
        auto merged = cudf::concatenate(touchedParts, gpu::stream(), mr());
        auto sorted = dedupLast(merged->view()).first;
        // Rows of the snapshot that were live there.
        cudf::numeric_scalar<int64_t> limit(static_cast<int64_t>(oldOffsets), true, gpu::stream(), mr());
        auto inOld = cudf::binary_operation(sorted->view(), limit, cudf::binary_operator::LESS, BOOL8,
            gpu::stream(), mr());
        auto kept = cudf::apply_boolean_mask(cudf::table_view({sorted->view()}), inOld->view(),
            gpu::stream(), mr());
        auto wasLive = liveAt(*old, kept->view().column(0), log2);
        auto touchedT = cudf::apply_boolean_mask(kept->view(), wasLive->view(), gpu::stream(), mr());
        auto touched = touchedT->view().column(0);
        if (touched.size() > 0) {
            std::vector<property_id_t> props; // properties the old version has
            for (auto& p : entry.properties) {
                if (hasColumn(*old, p.id)) {
                    props.push_back(p.id);
                }
            }
            auto hidden = gatherRows(entry, *old, touched, {TX_FROM_COLUMN, TX_VERSION_COLUMN}, log2);
            auto stillLive = liveAt(*cur, touched, log2);
            auto changed = logicalNot(stillLive->view()); // a delete ends the version
            cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream(), mr());
            auto mask = cudf::make_column_from_scalar(zero, touched.size(), gpu::stream(), mr());
            std::set<property_id_t> written; // columns of `props` this transaction wrote
            for (auto& [column, lists] : track->updated) {
                if (std::find(props.begin(), props.end(), column) == props.end()) {
                    continue; // added by this transaction: no older value
                }
                auto type = columnType(entry, column);
                auto oldT = gatherRows(entry, *old, touched, {column}, log2);
                auto curT = gatherRows(entry, *cur, touched, {column}, log2);
                std::unique_ptr<cudf::column> diff;
                if (isNested(type)) {
                    // Nested values cannot be compared element-wise here: a written one counts as
                    // changed.
                    std::vector<cudf::column_view> ls;
                    for (auto& l : lists) {
                        ls.push_back(l->view());
                    }
                    auto all = cudf::concatenate(ls, gpu::stream(), mr());
                    diff = cudf::contains(all->view(), touched, gpu::stream(), mr());
                } else {
                    diff = cudf::binary_operation(oldT->view().column(0), curT->view().column(0),
                        cudf::binary_operator::NULL_NOT_EQUALS, BOOL8, gpu::stream(), mr());
                }
                changed = logicalOr(changed->view(), diff->view());
                if (auto bit = maskBit(column)) {
                    cudf::numeric_scalar<int64_t> b(bit, true, gpu::stream(), mr());
                    auto bits = cudf::copy_if_else(b, zero, diff->view(), gpu::stream(), mr());
                    mask = cudf::binary_operation(mask->view(), bits->view(),
                        cudf::binary_operator::BITWISE_OR, INT64, gpu::stream(), mr());
                }
                written.insert(column);
            }
            // Only rows whose values changed (or were deleted) end a version.
            auto ended = cudf::apply_boolean_mask(
                cudf::table_view({touched, hidden->view().column(0), hidden->view().column(1),
                    mask->view(), stillLive->view()}),
                changed->view(), gpu::stream(), mr());
            auto n = ended->num_rows();
            if (n > 0) {
                auto e = ended->view();
                auto entities = e.column(0);
                // TX_VERSION + 1; every anchorInterval-th version is stored whole.
                cudf::numeric_scalar<int64_t> one(1, true, gpu::stream(), mr());
                auto version = cudf::binary_operation(e.column(2), one, cudf::binary_operator::ADD,
                    INT64, gpu::stream(), mr());
                cudf::numeric_scalar<int64_t> interval(
                    static_cast<int64_t>(std::max<uint32_t>(manager_.config().historyAnchorInterval, 1)),
                    true, gpu::stream(), mr());
                auto rem = cudf::binary_operation(version->view(), interval, cudf::binary_operator::MOD,
                    INT64, gpu::stream(), mr());
                auto isAnchor = cudf::binary_operation(rem->view(), zero, cudf::binary_operator::EQUAL,
                    BOOL8, gpu::stream(), mr());
                cudf::numeric_scalar<int64_t> all(ANCHOR_MASK, true, gpu::stream(), mr());
                auto finalMask = cudf::copy_if_else(all, e.column(3), isAnchor->view(), gpu::stream(), mr());
                auto anyResult = cudf::reduce(isAnchor->view(),
                    *cudf::make_any_aggregation<cudf::reduce_aggregation>(), BOOL8, gpu::stream(), mr());
                bool anyAnchor = static_cast<cudf::numeric_scalar<bool>&>(*anyResult).value(gpu::stream());
                auto seq = sequenceColumn(0, n);
                cudf::numeric_scalar<int64_t> minusOne(-1, true, gpu::stream(), mr());
                auto anchorMap = cudf::copy_if_else(seq->view(), minusOne, isAnchor->view(),
                    gpu::stream(), mr());
                auto layout = storedColumns(catalog(), historyId(table));
                std::vector<std::unique_ptr<cudf::column>> owned;
                std::vector<cudf::column_view> rows;
                auto add = [&](std::unique_ptr<cudf::column> c) {
                    owned.push_back(std::move(c));
                    rows.push_back(owned.back()->view());
                };
                for (auto& col : layout) {
                    switch (col.id) {
                    case ENTITY_COLUMN:
                        rows.push_back(entities);
                        break;
                    case TX_FROM_COLUMN:
                        rows.push_back(e.column(1));
                        break;
                    case TX_TO_COLUMN:
                        add(constantColumn(Value::fixed(timeType(), commitTs), timeType(), n));
                        break;
                    case MASK_COLUMN:
                        rows.push_back(finalMask->view());
                        break;
                    default: {
                        bool existed = col.id == SRC_COLUMN || col.id == DST_COLUMN ||
                                       std::find(props.begin(), props.end(), col.id) != props.end();
                        bool wrote = written.count(col.id) > 0;
                        bool stored = col.id < 0xFFFFFF00 && maskBit(col.id) == 0;
                        if (!existed || (!wrote && !anyAnchor && !stored)) {
                            add(constantColumn(Value::null(col.type), col.type, n));
                            break;
                        }
                        auto oldT = gatherRows(entry, *old, entities, {col.id}, log2);
                        auto values = oldT->view().column(0);
                        if (stored) {
                            add(copyColumn(values));
                            break;
                        }
                        // Stored where the mask says so.
                        std::unique_ptr<cudf::column> map;
                        if (auto bit = maskBit(col.id); bit && wrote) {
                            cudf::numeric_scalar<int64_t> b(bit, true, gpu::stream(), mr());
                            auto hit = cudf::binary_operation(finalMask->view(), b,
                                cudf::binary_operator::BITWISE_AND, INT64, gpu::stream(), mr());
                            auto has = cudf::binary_operation(hit->view(), zero, cudf::binary_operator::NOT_EQUAL,
                                BOOL8, gpu::stream(), mr());
                            map = cudf::copy_if_else(seq->view(), minusOne, has->view(), gpu::stream(), mr());
                        } else {
                            map = copyColumn(anchorMap->view()); // anchors only
                        }
                        add(gatherOrNull(values, map->view()));
                    }
                    }
                }
                auto hid = historyId(table);
                auto& hist = tableData(hid);
                auto start = hist.numOffsets;
                cudf::table_view rowsView(rows);
                setTable(hid, appendRows(manager_, hist, layout, rowsView));
                wal_->append(hid, start, rowsView);
                // The rows still live start a new version at this commit.
                auto again = cudf::apply_boolean_mask(cudf::table_view({entities, version->view()}),
                    e.column(4), gpu::stream(), mr());
                auto cols = again->release();
                newOffsets.push_back(std::move(cols[0]));
                newVersions.push_back(std::move(cols[1]));
            }
        }
    }
    // Rows inserted by this transaction.
    if (cur->numOffsets > oldOffsets) {
        auto appended = sequenceColumn(static_cast<int64_t>(oldOffsets),
            rowsInOneColumn(cur->numOffsets - oldOffsets, "the rows one transaction adds to " + entry.name));
        auto live = liveAt(*cur, appended->view(), log2);
        // A changelog import (TU-08) already gave its rows their transaction times.
        auto from = gatherRows(entry, *cur, appended->view(), {TX_FROM_COLUMN}, log2);
        auto unset = cudf::is_null(from->view().column(0), gpu::stream(), mr());
        auto wanted = logicalAnd(live->view(), unset->view());
        auto kept = cudf::apply_boolean_mask(cudf::table_view({appended->view()}), wanted->view(),
            gpu::stream(), mr());
        if (kept->num_rows() > 0) {
            auto zeros = constantColumn(Value(int64_t{0}), TypeID::INT64, kept->num_rows());
            newOffsets.push_back(std::move(kept->release()[0]));
            newVersions.push_back(std::move(zeros));
        }
    }
    if (newOffsets.empty()) {
        return;
    }
    auto offsets = concatTables(std::move(newOffsets)); // old rows first: still ascending
    auto versions = concatTables(std::move(newVersions));
    if (offsets->size() == 0) {
        return;
    }
    auto froms = constantColumn(Value::fixed(timeType(), commitTs), timeType(), offsets->size());
    auto writeHidden = [&](property_id_t column, const cudf::column_view& values, const LogicalType& type) {
        auto& data = tableData(table);
        auto next = scatterColumn(manager_, data, StoredColumn{column, type}, offsets->view(), values);
        {
            std::lock_guard lock(data.cacheMutex);
            next->pkIndex = data.pkIndex;
            next->topologies = data.topologies;
            next->incidence = data.incidence; // KERN-B2: same offsets, same liveness
            next->incidenceCovered = data.incidenceCovered;
            next->temporalGraphs = data.temporalGraphs;
            next->temporalGraphBases = data.temporalGraphBases;
            next->temporalShortcuts = data.temporalShortcuts;
            next->temporalShortcutBase = data.temporalShortcutBase;
            next->temporalShortcutCovered = data.temporalShortcutCovered;
        }
        setTable(table, next);
        wal_->update(table, column, offsets->view(), values);
    };
    writeHidden(TX_FROM_COLUMN, froms->view(), timeType());
    writeHidden(TX_VERSION_COLUMN, versions->view(), TypeID::INT64);
}

void Transaction::createHistoryTable(table_id_t table) {
    auto id = historyId(table);
    auto data = std::make_shared<TableData>();
    data->id = id;
    data->isRel = entryOf(catalog(), table).isRel();
    setTable(id, data);
    wal_->createTable(id, data->isRel);
}

// ---------------------------------------------------------------- changelog import (TU-08)

namespace {

// True where column a differs from the row before it; the first row is different.
std::unique_ptr<cudf::column> differsFromPrevious(const cudf::column_view& a) {
    auto n = a.size();
    auto result = boolColumn(true, n);
    if (n < 2) {
        return result;
    }
    auto prev = cudf::slice(a, {0, n - 1}, gpu::stream())[0];
    auto next = cudf::slice(a, {1, n}, gpu::stream())[0];
    auto ne = cudf::binary_operation(prev, next, cudf::binary_operator::NULL_NOT_EQUALS, BOOL8, gpu::stream(), mr());
    auto map = sequenceColumn(1, n - 1);
    auto scattered = cudf::scatter(cudf::table_view({ne->view()}), map->view(), cudf::table_view({result->view()}),
        gpu::stream(), mr());
    return std::move(scattered->release()[0]);
}

// Each value moved one row up / down, `fill` at the free end.
std::unique_ptr<cudf::column> shifted(const cudf::column_view& a, cudf::size_type by, const cudf::scalar& fill) {
    return cudf::shift(a, by, fill, gpu::stream(), mr());
}

} // namespace

CopyResult Transaction::copyChangelog(table_id_t table, const std::vector<std::string>& files, const ReadOptions& options,
    const std::vector<property_id_t>& properties, table_id_t relConnection) {
    requireWrite();
    auto& entry = catalog().getTable(table);
    auto props = properties;
    if (props.empty()) {
        for (auto& p : entry.properties) {
            if (!p.serial) {
                props.push_back(p.id);
            }
        }
    }
    FileSchema schema;
    schema.names = {"op", "time"};
    schema.types = {TypeID::STRING, TypeID::TIMESTAMP};
    if (entry.isRel()) {
        auto conn = relConnection == catalog::INVALID_TABLE_ID ? entry.connections.at(0) : *entry.findConnection(relConnection);
        relConnection = conn.id;
        schema.names.insert(schema.names.end(), {"from", "to"});
        schema.types.push_back(catalog().getTable(conn.src).primaryKeyProperty().type);
        schema.types.push_back(catalog().getTable(conn.dst).primaryKeyProperty().type);
    }
    for (auto p : props) {
        auto def = entry.findProperty(p);
        schema.names.push_back(def->name);
        schema.types.push_back(def->type);
    }
    // The whole log: its order is by key and time, across blocks and files.
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (auto& f : files) {
        for (auto& path : expandFilePattern(f)) {
            FileScanner scanner(path, options, &schema, options.blockBytes);
            while (true) {
                checkInterrupt();
                auto read = scanner.next();
                if (!read) {
                    break;
                }
                if (read->chunk.numRows() > 0) {
                    parts.push_back(std::move(read->chunk.table));
                }
            }
        }
    }
    CopyResult result;
    if (parts.empty()) {
        return result;
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    auto all = parts.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream(), mr());
    return importChangelog(table, all->view(), props, relConnection);
}

CopyResult Transaction::copyChangelog(table_id_t table, const cudf::table_view& rows,
    const std::vector<property_id_t>& properties, table_id_t relConnection) {
    requireWrite();
    auto& entry = catalog().getTable(table);
    auto props = properties;
    if (props.empty()) {
        for (auto& p : entry.properties) {
            if (!p.serial) {
                props.push_back(p.id);
            }
        }
    }
    std::vector<LogicalType> types{TypeID::STRING, TypeID::TIMESTAMP};
    if (entry.isRel()) {
        auto conn = relConnection == catalog::INVALID_TABLE_ID ? entry.connections.at(0) : *entry.findConnection(relConnection);
        relConnection = conn.id;
        types.push_back(catalog().getTable(conn.src).primaryKeyProperty().type);
        types.push_back(catalog().getTable(conn.dst).primaryKeyProperty().type);
    }
    for (auto p : props) {
        types.push_back(entry.findProperty(p)->type);
    }
    if (types.size() != static_cast<size_t>(rows.num_columns())) {
        throw CopyException("A changelog for " + entry.name + " has " + std::to_string(types.size()) +
                            " columns: op, time, then the table's; got " + std::to_string(rows.num_columns()) + ".");
    }
    std::vector<std::unique_ptr<cudf::column>> converted;
    for (size_t i = 0; i < types.size(); i++) {
        converted.push_back(convertColumn(rows.column(static_cast<int>(i)), types[i]));
    }
    cudf::table t(std::move(converted));
    return importChangelog(table, t.view(), props, relConnection);
}

CopyResult Transaction::importChangelog(table_id_t table, const cudf::table_view& input,
    const std::vector<property_id_t>& props, table_id_t relConnection) {
    auto& entry = catalog().getTable(table);
    auto storageId = entry.isRel() ? relConnection : table;
    auto extra = entry.isRel() ? 2 : 0; // FROM, TO columns between time and the properties
    auto n = input.num_rows();
    CopyResult result;
    result.rowsCopied = static_cast<uint64_t>(n);
    if (n == 0) {
        return result;
    }
    auto propColumn = [&](property_id_t p) {
        auto it = std::find(props.begin(), props.end(), p);
        return it == props.end() ? -1 : static_cast<int>(it - props.begin()) + 2 + extra;
    };
    if (input.column(0).null_count() > 0 || input.column(1).null_count() > 0) {
        throw CopyException("A changelog needs an operation and a time on every row.");
    }
    auto valid = cudf::strings::regex_program::create("^\\s*[IiUuDd]");
    auto isOp = cudf::strings::contains_re(cudf::strings_column_view(input.column(0)), *valid, gpu::stream(), mr());
    auto anyBad = cudf::reduce(isOp->view(), *cudf::make_all_aggregation<cudf::reduce_aggregation>(), BOOL8, gpu::stream(), mr());
    if (!static_cast<cudf::numeric_scalar<bool>&>(*anyBad).value(gpu::stream())) {
        throw CopyException("A changelog operation must be INSERT, UPDATE or DELETE.");
    }
    auto del = cudf::strings::regex_program::create("^\\s*[Dd]");
    auto isDeleteRaw = cudf::strings::contains_re(cudf::strings_column_view(input.column(0)), *del, gpu::stream(), mr());
    auto now = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    auto future = compareTime(input.column(1), now, cudf::binary_operator::GREATER);
    auto anyFuture = cudf::reduce(future->view(), *cudf::make_any_aggregation<cudf::reduce_aggregation>(), BOOL8, gpu::stream(), mr());
    if (static_cast<cudf::numeric_scalar<bool>&>(*anyFuture).value(gpu::stream())) {
        throw CopyException("A changelog cannot hold transaction times in the future.");
    }
    // The key of an entity: the primary key (with the version's start on a WITHOUT OVERLAPS table);
    // a rel: its end nodes.
    std::vector<std::unique_ptr<cudf::column>> keyOwned;
    std::vector<cudf::column_view> keys;
    auto& t = entry.temporal;
    if (entry.isRel()) {
        auto conn = *entry.findConnection(relConnection);
        auto s = lookupPrimaryKey(conn.src, input.column(2));
        auto d = lookupPrimaryKey(conn.dst, input.column(3));
        if (s->null_count() > 0 || d->null_count() > 0) {
            throw CopyException("A changelog rel of " + entry.name + " has an end node that does not exist.");
        }
        keyOwned.push_back(std::move(s));
        keyOwned.push_back(std::move(d));
        keys = {keyOwned[0]->view(), keyOwned[1]->view()};
    } else {
        auto pk = propColumn(entry.primaryKey);
        if (pk < 0) {
            throw CopyException("A changelog for " + entry.name + " needs its primary key.");
        }
        keys.push_back(input.column(pk));
        if (t.withoutOverlaps && propColumn(t.validFrom) >= 0) {
            keys.push_back(input.column(propColumn(t.validFrom)));
        }
        auto index = primaryKeyIndex(entry, tableData(table));
        auto existing = lookupKeys(*index, keys[0]);
        if (existing->null_count() < n) {
            throw CopyException("A changelog for " + entry.name + " holds keys the table already has.");
        }
    }
    // Sorted by key, then time; a delete and an insert at one time keep their order in the log.
    std::vector<cudf::column_view> columns;
    for (int c = 0; c < input.num_columns(); c++) {
        columns.push_back(input.column(c));
    }
    columns.push_back(isDeleteRaw->view());
    for (auto& k : keys) {
        columns.push_back(k);
    }
    auto sortKeys = keys;
    sortKeys.push_back(input.column(1));
    auto sorted = cudf::stable_sort_by_key(cudf::table_view(columns), cudf::table_view(sortKeys), {}, {}, gpu::stream(), mr());
    auto v = sorted->view();
    auto isDelete = v.column(input.num_columns());
    auto time = v.column(1);
    // A new entity where the key changes or the row before it was a delete.
    auto newKey = differsFromPrevious(v.column(input.num_columns() + 1));
    for (size_t k = 1; k < keys.size(); k++) {
        auto other = differsFromPrevious(v.column(input.num_columns() + 1 + static_cast<int>(k)));
        newKey = logicalOr(newKey->view(), other->view());
    }
    cudf::numeric_scalar<bool> truth(true, true, gpu::stream(), mr());
    cudf::numeric_scalar<bool> falsity(false, true, gpu::stream(), mr());
    auto afterDelete = shifted(isDelete, 1, falsity);
    auto starts = logicalOr(newKey->view(), afterDelete->view());
    if (static_cast<cudf::numeric_scalar<bool>&>(*cudf::reduce(logicalAnd(starts->view(), isDelete)->view(),
            *cudf::make_any_aggregation<cudf::reduce_aggregation>(), BOOL8, gpu::stream(), mr())).value(gpu::stream())) {
        throw CopyException("A changelog deletes a key it has not inserted.");
    }
    auto startInts = cudf::cast(starts->view(), INT64, gpu::stream(), mr());
    auto oneBased = cudf::scan(startInts->view(), *cudf::make_sum_aggregation<cudf::scan_aggregation>(),
        cudf::scan_type::INCLUSIVE, cudf::null_policy::EXCLUDE, gpu::stream(), mr());
    cudf::numeric_scalar<int64_t> one(1, true, gpu::stream(), mr());
    auto entityIndex = cudf::binary_operation(oneBased->view(), one, cudf::binary_operator::SUB, INT64, gpu::stream(), mr());
    // A version ends at the next change of its entity.
    auto nextStarts = shifted(starts->view(), -1, truth);
    auto noTime = timeScalar(0);
    noTime->set_valid_async(false, gpu::stream());
    auto nextTime = shifted(time, -1, *noTime);
    auto nullEnd = timeScalar(0);
    nullEnd->set_valid_async(false, gpu::stream());
    auto ends = cudf::copy_if_else(*nullEnd, nextTime->view(), nextStarts->view(), gpu::stream(), mr());
    // Rows that are versions: everything but the deletes.
    auto isVersion = logicalNot(isDelete);
    std::vector<cudf::column_view> versionColumns{entityIndex->view(), time, ends->view()};
    for (size_t i = 0; i < props.size(); i++) {
        versionColumns.push_back(v.column(static_cast<int>(i) + 2 + extra));
    }
    if (entry.isRel()) {
        versionColumns.push_back(keyOwned.empty() ? v.column(0) : v.column(input.num_columns() + 1));
        versionColumns.push_back(v.column(input.num_columns() + 2));
    }
    auto versionsT = cudf::apply_boolean_mask(cudf::table_view(versionColumns), isVersion->view(), gpu::stream(), mr());
    auto w = versionsT->view();
    auto numVersions = w.num_rows();
    auto vEntity = w.column(0);
    auto vFrom = w.column(1);
    auto vTo = w.column(2);
    // The last version of each entity goes to the main table.
    auto nextEntity = [&] {
        cudf::numeric_scalar<int64_t> none(-1, true, gpu::stream(), mr());
        return shifted(vEntity, -1, none);
    }();
    auto isLast = cudf::binary_operation(vEntity, nextEntity->view(), cudf::binary_operator::NOT_EQUAL, BOOL8, gpu::stream(), mr());
    auto seq = sequenceColumn(0, numVersions);
    auto lastPos = cudf::apply_boolean_mask(cudf::table_view({seq->view(), vEntity}), isLast->view(), gpu::stream(), mr());
    auto mainRows = cudf::gather(w, lastPos->view().column(0), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    auto numEntities = mainRows->num_rows();
    // Versions before it: position in the entity's run.
    auto firstOfEntity = differsFromPrevious(vEntity);
    auto firstPos = cudf::copy_if_else(seq->view(), *[&] { auto s = std::make_unique<cudf::numeric_scalar<int64_t>>(0, false, gpu::stream(), mr()); return s; }(),
        firstOfEntity->view(), gpu::stream(), mr());
    auto filled = cudf::replace_nulls(firstPos->view(), cudf::replace_policy::PRECEDING, gpu::stream(), mr());
    auto versionNumber = cudf::binary_operation(seq->view(), filled->view(), cudf::binary_operator::SUB, INT64, gpu::stream(), mr());
    auto lastNumbers = cudf::gather(cudf::table_view({versionNumber->view()}), lastPos->view().column(0),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    // Entities still alive at the end of the log; the deleted ones stay as dead rows.
    auto ended = cudf::is_valid(mainRows->view().column(2), gpu::stream(), mr());
    // Appended to the main table at start + entity.
    auto& data = tableData(storageId);
    auto start = data.numOffsets;
    auto layout = storedColumns(catalog(), storageId);
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> mainColumns;
    auto m = mainRows->view();
    for (auto& col : layout) {
        if (col.id == TX_FROM_COLUMN) {
            mainColumns.push_back(m.column(1));
        } else if (col.id == TX_VERSION_COLUMN) {
            mainColumns.push_back(lastNumbers->view().column(0));
        } else if (col.id == SRC_COLUMN || col.id == DST_COLUMN) {
            auto conn = *entry.findConnection(relConnection);
            auto ids = offsetsToIds(col.id == SRC_COLUMN ? conn.src : conn.dst,
                m.column(3 + static_cast<int>(props.size()) + (col.id == SRC_COLUMN ? 0 : 1)));
            owned.push_back(std::move(ids));
            mainColumns.push_back(owned.back()->view());
        } else {
            auto pos = std::find(props.begin(), props.end(), col.id);
            if (pos != props.end()) {
                mainColumns.push_back(m.column(3 + static_cast<int>(pos - props.begin())));
            } else {
                auto def = entry.findProperty(col.id);
                owned.push_back(constantColumn(def->defaultValue, col.type, numEntities));
                mainColumns.push_back(owned.back()->view());
            }
        }
    }
    logCatalogIfChanged();
    cudf::table_view mainView(mainColumns);
    auto appended = appendRows(manager_, data, layout, mainView);
    setTable(storageId, appended);
    wal_->append(storageId, start, mainView);
    // The older versions, and the last one of deleted entities: complete rows, anchors.
    auto stays = logicalAnd(isLast->view(), cudf::is_null(vTo, gpu::stream(), mr())->view());
    auto toHistory = logicalNot(stays->view());
    auto histRows = cudf::apply_boolean_mask(w, toHistory->view(), gpu::stream(), mr());
    if (histRows->num_rows() > 0) {
        auto h = histRows->view();
        cudf::numeric_scalar<int64_t> base(static_cast<int64_t>(start), true, gpu::stream(), mr());
        auto entities = cudf::binary_operation(h.column(0), base, cudf::binary_operator::ADD, INT64, gpu::stream(), mr());
        auto mask = constantColumn(Value(ANCHOR_MASK), TypeID::INT64, h.num_rows());
        auto hid = historyId(storageId);
        auto histLayout = storedColumns(catalog(), hid);
        std::vector<std::unique_ptr<cudf::column>> histOwned;
        std::vector<cudf::column_view> histColumns;
        for (auto& col : histLayout) {
            switch (col.id) {
            case ENTITY_COLUMN: histColumns.push_back(entities->view()); break;
            case TX_FROM_COLUMN: histColumns.push_back(h.column(1)); break;
            case TX_TO_COLUMN: histColumns.push_back(h.column(2)); break;
            case MASK_COLUMN: histColumns.push_back(mask->view()); break;
            case SRC_COLUMN:
            case DST_COLUMN: {
                auto conn = *entry.findConnection(relConnection);
                histOwned.push_back(offsetsToIds(col.id == SRC_COLUMN ? conn.src : conn.dst,
                    h.column(3 + static_cast<int>(props.size()) + (col.id == SRC_COLUMN ? 0 : 1))));
                histColumns.push_back(histOwned.back()->view());
                break;
            }
            default: {
                auto pos = std::find(props.begin(), props.end(), col.id);
                if (pos != props.end()) {
                    histColumns.push_back(h.column(3 + static_cast<int>(pos - props.begin())));
                } else {
                    auto def = entry.findProperty(col.id);
                    histOwned.push_back(constantColumn(def->defaultValue, col.type, h.num_rows()));
                    histColumns.push_back(histOwned.back()->view());
                }
            }
            }
        }
        auto& hist = tableData(hid);
        auto histStart = hist.numOffsets;
        cudf::table_view histView(histColumns);
        setTable(hid, appendRows(manager_, hist, histLayout, histView));
        wal_->append(hid, histStart, histView);
    }
    // Deleted entities are dead rows holding their last values.
    auto offsets = sequenceColumn(static_cast<int64_t>(start), numEntities);
    auto dead = cudf::apply_boolean_mask(cudf::table_view({offsets->view()}), ended->view(), gpu::stream(), mr());
    if (dead->num_rows() > 0) {
        setTable(storageId, markDeleted(manager_, tableData(storageId), dead->view().column(0), &versionMarks_));
        wal_->remove(storageId, dead->view().column(0));
    }
    if (t.withoutOverlaps) {
        checkNoOverlap(table, m.column(3 + static_cast<int>(std::find(props.begin(), props.end(), entry.primaryKey) - props.begin())));
    }
    return result;
}

// ---------------------------------------------------------------- temporal DDL

namespace {

std::vector<table_id_t> storageIds(const catalog::TableEntry& entry) {
    std::vector<table_id_t> ids;
    if (entry.isNode()) {
        ids.push_back(entry.id);
    } else {
        for (auto& c : entry.connections) {
            ids.push_back(c.id);
        }
    }
    return ids;
}

} // namespace

void Transaction::setEventTime(table_id_t table, const std::string& column) {
    auto t = catalog().getTable(table).temporal;
    auto p = catalog().getTable(table).findProperty(column);
    if (!p) {
        throw BinderException(catalog().getTable(table).name + " table does not have property " + column + ".");
    }
    t.eventTime = p->id;
    catalogForWrite().setTemporal(table, t);
    logCatalogIfChanged();
}

void Transaction::dropEventTime(table_id_t table) {
    auto t = catalog().getTable(table).temporal;
    t.eventTime = catalog::INVALID_PROPERTY_ID;
    catalogForWrite().setTemporal(table, t);
    logCatalogIfChanged();
}

void Transaction::addValidTime(table_id_t table, const std::string& validFrom, const std::string& validTo) {
    auto* vfDef = catalog().getTable(table).findProperty(validFrom);
    auto* vtDef = catalog().getTable(table).findProperty(validTo);
    LogicalType type = vfDef ? vfDef->type : vtDef ? vtDef->type : LogicalType(TypeID::TIMESTAMP);
    if (!vfDef) {
        addProperty(table, catalog::PropertyDefinition(validFrom, type));
    }
    if (!vtDef) {
        addProperty(table, catalog::PropertyDefinition(validTo, type));
    }
    auto& entry = catalog().getTable(table);
    auto temporal = entry.temporal;
    temporal.validFrom = entry.findProperty(validFrom)->id;
    temporal.validTo = entry.findProperty(validTo)->id;
    catalogForWrite().setTemporal(table, temporal);
    logCatalogIfChanged();
    // Rows without a start hold from -infinity (TD-08); a NULL end already means +infinity.
    auto& now = catalog().getTable(table);
    auto vf = temporal.validFrom;
    auto low = validTimeBound(now.findProperty(vf)->type, false);
    for (auto id : storageIds(now)) {
        for (uint32_t s = 0; s < numSegments(id); s++) {
            auto rows = readSegment(id, s, {ID_COLUMN, vf});
            auto missing = cudf::is_null(rows.table->view().column(1), gpu::stream(), mr());
            auto ids = cudf::apply_boolean_mask(cudf::table_view({rows.table->view().column(0)}),
                missing->view(), gpu::stream(), mr());
            if (ids->num_rows() > 0) {
                auto values = constantColumn(low, now.findProperty(vf)->type, ids->num_rows());
                updateProperty(id, ids->view().column(0), vf, values->view());
            }
        }
    }
}

void Transaction::dropValidTime(table_id_t table) {
    auto& entry = catalog().getTable(table);
    auto temporal = entry.temporal;
    if (temporal.withoutOverlaps) {
        // The key becomes a plain primary key again: it needs one row per key.
        auto index = primaryKeyIndex(entry, tableData(table));
        auto distinct = cudf::distinct(cudf::table_view({index->keys->view()}), {0},
            cudf::duplicate_keep_option::KEEP_ANY, cudf::null_equality::EQUAL,
            cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
        if (distinct->num_rows() != index->keys->size()) {
            throw RuntimeException("Cannot drop VALID TIME of " + entry.name +
                                   ": some primary keys have several versions.");
        }
    }
    temporal.validFrom = temporal.validTo = catalog::INVALID_PROPERTY_ID;
    temporal.withoutOverlaps = false;
    temporal.enforceReferentialIntegrity = false;
    catalogForWrite().setTemporal(table, temporal);
    logCatalogIfChanged();
}

void Transaction::addSystemVersioning(table_id_t table) {
    auto temporal = catalog().getTable(table).temporal;
    if (temporal.systemVersioning) {
        throw RuntimeException(catalog().getTable(table).name + " is already system-versioned.");
    }
    temporal.systemVersioning = true;
    catalogForWrite().setTemporal(table, temporal);
    logCatalogIfChanged();
    auto from = Value::fixed(timeType(), INT64_MIN); // existing rows: [-infinity, +infinity)
    auto version = Value(int64_t{0});
    for (auto id : storageIds(catalog().getTable(table))) {
        setTable(id, addColumn(manager_, tableData(id), StoredColumn{TX_FROM_COLUMN, timeType()}, from));
        wal_->addColumn(id, TX_FROM_COLUMN, timeType(), from);
        setTable(id, addColumn(manager_, tableData(id), StoredColumn{TX_VERSION_COLUMN, TypeID::INT64}, version));
        wal_->addColumn(id, TX_VERSION_COLUMN, TypeID::INT64, version);
        createHistoryTable(id);
    }
}

void Transaction::dropSystemVersioning(table_id_t table) {
    auto temporal = catalog().getTable(table).temporal;
    if (!temporal.systemVersioning) {
        throw RuntimeException(catalog().getTable(table).name + " is not system-versioned.");
    }
    temporal.systemVersioning = false;
    temporal.historyRetention.reset();
    catalogForWrite().setTemporal(table, temporal);
    logCatalogIfChanged();
    for (auto id : storageIds(catalog().getTable(table))) {
        for (auto column : {TX_FROM_COLUMN, TX_VERSION_COLUMN}) {
            setTable(id, dropColumn(tableData(id), column));
            wal_->dropColumn(id, column);
        }
        setTable(historyId(id), nullptr);
        wal_->dropTable(historyId(id));
    }
}

void Transaction::setHistoryRetention(table_id_t table, std::optional<catalog::IntervalSpec> retention) {
    auto temporal = catalog().getTable(table).temporal;
    if (!temporal.systemVersioning) {
        throw RuntimeException(catalog().getTable(table).name +
                               " is not system-versioned: it keeps no history.");
    }
    temporal.historyRetention = retention;
    catalogForWrite().setTemporal(table, temporal);
    logCatalogIfChanged();
}

// ---------------------------------------------------------------- reading history

namespace {

// History rows with TX_TO > lo, sorted by (ENTITY, TX_FROM): ENTITY, TX_FROM, TX_TO, then `columns`
// complete (each value taken from the nearest row at or after this one that stores it, or else the
// main table).
std::unique_ptr<cudf::table> completeHistory(const catalog::TableEntry& entry, const TableData& main,
    const TableData& hist, const std::vector<property_id_t>& columns, int64_t lo, uint32_t log2) {
    std::vector<property_id_t> read{ENTITY_COLUMN, TX_FROM_COLUMN, TX_TO_COLUMN, MASK_COLUMN};
    for (auto c : columns) {
        if (c != SRC_COLUMN && c != DST_COLUMN) {
            read.push_back(c);
        }
    }
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (uint32_t s = 0; s < hist.segments.size(); s++) {
        // TX_TO ascends with the offset: the zone map skips everything older than lo.
        auto stats = hist.segments[s]->column(TX_TO_COLUMN).stats();
        if (!stats.max.isNull() && stats.max.get<int64_t>() <= lo) {
            continue;
        }
        auto rows = readSegmentRows(entry, hist, s, read);
        auto keep = compareTime(rows.table->view().column(2), lo, cudf::binary_operator::GREATER);
        parts.push_back(cudf::apply_boolean_mask(rows.table->view(), keep->view(), gpu::stream(), mr()));
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        if (p->num_rows() > 0) {
            views.push_back(p->view());
        }
    }
    auto outOf = [&](cudf::table_view t) {
        std::vector<int> keys{0, 1};
        return cudf::sort_by_key(t, t.select(keys), {}, {}, gpu::stream(), mr());
    };
    if (views.empty()) {
        std::vector<std::unique_ptr<cudf::column>> empty;
        empty.push_back(sequenceColumn(0, 0));
        empty.push_back(constantColumn(Value::null(timeType()), timeType(), 0));
        empty.push_back(constantColumn(Value::null(timeType()), timeType(), 0));
        for (auto c : columns) {
            auto type = columnType(entry, c);
            empty.push_back(constantColumn(Value::null(type), type, 0));
        }
        return std::make_unique<cudf::table>(std::move(empty));
    }
    auto sorted = views.size() == 1 ? outOf(views[0]) : outOf(cudf::concatenate(views, gpu::stream(), mr())->view());
    auto h = sorted->view();
    auto n = h.num_rows();
    auto entities = h.column(0);
    cudf::groupby::groupby groups(cudf::table_view({entities}), cudf::null_policy::EXCLUDE,
        cudf::sorted::YES);
    auto seq = sequenceColumn(0, n);
    cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream(), mr());
    cudf::numeric_scalar<int64_t> nullPos(0, false, gpu::stream(), mr());
    std::vector<std::unique_ptr<cudf::column>> out;
    out.push_back(std::make_unique<cudf::column>(entities, gpu::stream(), mr()));
    out.push_back(std::make_unique<cudf::column>(h.column(1), gpu::stream(), mr()));
    out.push_back(std::make_unique<cudf::column>(h.column(2), gpu::stream(), mr()));
    int next = 4;
    for (auto c : columns) {
        auto mainValues = gatherRows(entry, main, entities, {c}, log2);
        if (c == SRC_COLUMN || c == DST_COLUMN) {
            out.push_back(std::move(mainValues->release()[0])); // never change
            continue;
        }
        auto stored = h.column(next++);
        std::unique_ptr<cudf::column> present;
        if (auto bit = maskBit(c)) {
            cudf::numeric_scalar<int64_t> b(bit, true, gpu::stream(), mr());
            auto hit = cudf::binary_operation(h.column(3), b, cudf::binary_operator::BITWISE_AND, INT64,
                gpu::stream(), mr());
            present = cudf::binary_operation(hit->view(), zero, cudf::binary_operator::NOT_EQUAL, BOOL8,
                gpu::stream(), mr());
        } else {
            present = boolColumn(true, n);
        }
        // Position of the row that holds the value: this one, or the next one in the entity's chain
        // that stores the column; else the main row (position n + r below).
        auto pos = cudf::copy_if_else(seq->view(), nullPos, present->view(), gpu::stream(), mr());
        std::vector<cudf::replace_policy> policy{cudf::replace_policy::FOLLOWING};
        auto [keys, filled] = groups.replace_nulls(cudf::table_view({pos->view()}), policy, gpu::stream(), mr());
        cudf::numeric_scalar<int64_t> offset(n, true, gpu::stream(), mr());
        auto fallback = cudf::binary_operation(seq->view(), offset, cudf::binary_operator::ADD, INT64,
            gpu::stream(), mr());
        auto index = cudf::replace_nulls(filled->view().column(0), fallback->view(), gpu::stream(), mr());
        auto source = cudf::concatenate(std::vector<cudf::column_view>{stored, mainValues->view().column(0)},
            gpu::stream(), mr());
        out.push_back(gatherOrNull(source->view(), index->view()));
    }
    return std::make_unique<cudf::table>(std::move(out));
}

// `offsets` (INT64, sorted, unique) -> whether each offset of a segment is listed: scatter helper.
std::shared_ptr<Segment> copySegment(const Segment& seg) {
    auto copy = std::make_shared<Segment>();
    copy->startOffset = seg.startOffset;
    copy->numOffsets = seg.numOffsets;
    copy->numRows = seg.numRows;
    copy->columns = seg.columns;
    // A checkpoint may be storing these right now.
    copy->liveChunk = std::atomic_load(&seg.liveChunk);
    copy->versions = std::atomic_load(&seg.versions);
    copy->visibleVersion = seg.visibleVersion;
    copy->baseLive = seg.baseLive;
    copy->asOf = seg.asOf;
    return copy;
}

} // namespace

int64_t lastChangeOfTable(const TableData& main, const TableData& hist) {
    int64_t last = INT64_MIN;
    for (const auto& seg : main.segments) {
        auto stats = seg->column(TX_FROM_COLUMN).stats();
        if (!stats.max.isNull()) {
            last = std::max(last, stats.max.get<int64_t>());
        }
    }
    for (const auto& seg : hist.segments) {
        auto stats = seg->column(TX_TO_COLUMN).stats();
        if (!stats.max.isNull()) {
            last = std::max(last, stats.max.get<int64_t>());
        }
    }
    return last;
}

std::shared_ptr<const TableData> rebuildTableAsOf(StorageManager& manager, const catalog::TableEntry& entry,
    const TableData& main, const TableData& hist, int64_t ts) {
    auto log2 = manager.config().segmentSizeLog2;
    auto result = main.clone();
    std::vector<property_id_t> columns;
    std::vector<LogicalType> types;
    for (auto& p : entry.properties) {
        columns.push_back(p.id);
        types.push_back(p.type);
    }
    // The version of each entity at ts is the oldest history row that ended after ts, if it had
    // begun by then.
    auto complete = completeHistory(entry, main, hist, columns, ts, log2);
    std::unique_ptr<cudf::table> oldest;
    if (complete->num_rows() > 0) {
        auto first = cudf::stable_distinct(complete->view(), {0}, cudf::duplicate_keep_option::KEEP_FIRST,
            cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
        auto begun = compareTime(first->view().column(1), ts, cudf::binary_operator::LESS_EQUAL);
        oldest = cudf::apply_boolean_mask(first->view(), begun->view(), gpu::stream(), mr());
    }
    bool anyPast = oldest && oldest->num_rows() > 0;
    StorageManager::AsOfStats counted;
    counted.tablesRebuilt = 1;
    counted.entitiesFromHistory = anyPast ? static_cast<uint64_t>(oldest->num_rows()) : 0;
    // Live rows at ts, segment by segment; most segments are untouched and stay shared.
    std::vector<SegmentRange> ranges;
    if (anyPast) {
        ranges = segmentRanges(oldest->view().column(0), log2);
    }
    uint64_t numRows = 0;
    size_t r = 0;
    auto schedule = [&](uint32_t s) -> const SegmentRange* {
        while (r < ranges.size() && ranges[r].segment < s) {
            r++;
        }
        return r < ranges.size() && ranges[r].segment == s ? &ranges[r] : nullptr;
    };
    for (uint32_t s = 0; s < result->segments.size(); s++) {
        auto& seg = *result->segments[s];
        auto stats = seg.column(TX_FROM_COLUMN).stats();
        bool allBegun = stats.nullCount == 0 && !stats.max.isNull() && stats.max.get<int64_t>() <= ts;
        auto* range = schedule(s);
        if (allBegun && !range) {
            numRows += static_cast<uint64_t>(seg.numRows);
            counted.segmentsShared++;
            continue;
        }
        counted.segmentsRebuilt++;
        std::shared_ptr<const cudf::column> livePin = seg.liveMask();
        if (!livePin) {
            livePin = boolColumn(true, seg.numOffsets);
        }
        // Rows of this segment with a version from the history store are live whatever became of them.
        auto setHistoryRows = [&](const cudf::column_view& mask) {
            if (!range) {
                return std::make_unique<cudf::column>(mask, gpu::stream(), mr());
            }
            auto offs = cudf::slice(oldest->view().column(0), {range->begin, range->end}, gpu::stream())[0];
            cudf::numeric_scalar<int64_t> base(static_cast<int64_t>(seg.startOffset), true, gpu::stream(), mr());
            auto local = cudf::binary_operation(offs, base, cudf::binary_operator::SUB, INT64, gpu::stream(), mr());
            auto trues = boolColumn(true, range->end - range->begin);
            auto scattered = cudf::scatter(cudf::table_view({trues->view()}), local->view(),
                cudf::table_view({mask}), gpu::stream(), mr());
            return std::move(scattered->release()[0]);
        };
        auto fromPin = seg.column(TX_FROM_COLUMN).device();
        auto begun = compareTime(fromPin->view(), ts, cudf::binary_operator::LESS_EQUAL);
        auto begunFalse = nullIsFalse(begun->view());
        auto visible = setHistoryRows(logicalAnd(livePin->view(), begunFalse->view())->view());
        auto sum = cudf::reduce(visible->view(), *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
            INT64, gpu::stream(), mr());
        auto count = static_cast<cudf::numeric_scalar<int64_t>&>(*sum).value(gpu::stream());
        auto next = copySegment(seg);
        // TE-01: not a mask of the rows visible at ts: the scan's kernel tests that (Segment::asOf).
        next->baseLive = makeChunk(manager, setHistoryRows(livePin->view()), TypeID::BOOL, main.id, LIVE_COLUMN);
        next->asOf = ts;
        next->liveChunk = nullptr;
        next->versions = nullptr;
        next->visibleVersion = 0;
        next->numRows = static_cast<size_type>(count);
        result->segments[s] = std::move(next);
        numRows += static_cast<uint64_t>(count);
    }
    result->numRows = numRows;
    manager.noteAsOf(counted);
    if (anyPast) {
        auto o = oldest->view();
        auto offsets = o.column(0);
        // TX_TO exists only where a version ended: other rows read it as NULL.
        for (auto& range : ranges) {
            auto next = copySegment(*result->segments[range.segment]);
            next->columns[TX_TO_COLUMN] = makeChunk(manager,
                constantColumn(Value::null(timeType()), timeType(), next->numOffsets), timeType(), main.id,
                TX_TO_COLUMN);
            result->segments[range.segment] = std::move(next);
        }
        std::shared_ptr<const TableData> table = result;
        table = scatterColumn(manager, *table, StoredColumn{TX_FROM_COLUMN, timeType()}, offsets, o.column(1));
        table = scatterColumn(manager, *table, StoredColumn{TX_TO_COLUMN, timeType()}, offsets, o.column(2));
        for (size_t c = 0; c < columns.size(); c++) {
            table = scatterColumn(manager, *table, StoredColumn{columns[c], types[c]}, offsets,
                o.column(static_cast<int>(c) + 3));
        }
        return table;
    }
    return result;
}

std::shared_ptr<const TableData> purgeHistoryBefore(StorageManager& manager, const catalog::TableEntry& entry,
    const TableData& hist, const catalog::Catalog& catalog, table_id_t id, int64_t cutoff) {
    bool anyOld = false;
    for (auto& seg : hist.segments) {
        auto stats = seg->column(TX_TO_COLUMN).stats();
        if (!stats.min.isNull() && stats.min.get<int64_t>() <= cutoff) {
            anyOld = true;
            break;
        }
    }
    if (!anyOld) {
        return nullptr;
    }
    auto layout = storedColumns(catalog, id);
    std::vector<property_id_t> columns;
    for (auto& c : layout) {
        columns.push_back(c.id);
    }
    std::shared_ptr<const TableData> next = [&] {
        auto t = std::make_shared<TableData>();
        t->id = hist.id;
        t->isRel = hist.isRel;
        return t;
    }();
    int toColumn = 2;
    for (uint32_t s = 0; s < hist.segments.size(); s++) {
        auto rows = readSegmentRows(entry, hist, s, columns);
        auto keep = compareTime(rows.table->view().column(toColumn), cutoff, cudf::binary_operator::GREATER);
        auto kept = cudf::apply_boolean_mask(rows.table->view(), keep->view(), gpu::stream(), mr());
        if (kept->num_rows() > 0) {
            next = appendRows(manager, *next, layout, kept->view());
        }
    }
    return next;
}

Value validTimeBound(const LogicalType& type, bool max) {
    switch (type.id()) {
    case TypeID::INT8: return Value::fixed(type, static_cast<int8_t>(max ? INT8_MAX : INT8_MIN));
    case TypeID::INT16: return Value::fixed(type, static_cast<int16_t>(max ? INT16_MAX : INT16_MIN));
    case TypeID::INT32:
    case TypeID::DATE: return Value::fixed(type, max ? INT32_MAX : INT32_MIN);
    case TypeID::UINT8: return Value::fixed(type, static_cast<uint8_t>(max ? UINT8_MAX : 0));
    case TypeID::UINT16: return Value::fixed(type, static_cast<uint16_t>(max ? UINT16_MAX : 0));
    case TypeID::UINT32: return Value::fixed(type, max ? UINT32_MAX : 0u);
    case TypeID::UINT64: return Value::fixed(type, max ? UINT64_MAX : uint64_t{0});
    default: return Value::fixed(type, max ? INT64_MAX : INT64_MIN);
    }
}

// ---------------------------------------------------------------- public history reads

Chunk Transaction::versionsBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from,
    std::optional<int64_t> to) const {
    auto& entry = entryOf(catalog(), table);
    if (!entry.temporal.systemVersioning) {
        throw RuntimeException("Table " + entry.name + " is not system-versioned.");
    }
    auto& main = tableData(table);
    auto hi = to ? *to : INT64_MAX;
    if (hi <= from) { // an empty range: nothing began before `to` and ended after `from`
        from = INT64_MAX;
        hi = INT64_MIN;
    }
    auto hist = completeHistory(entry, main, tableData(historyId(table)), columns, from, segmentSizeLog2());
    // Old versions that began before `to`.
    auto oldKeep = compareTime(hist->view().column(1), hi, cudf::binary_operator::LESS);
    auto old = cudf::apply_boolean_mask(hist->view(), oldKeep->view(), gpu::stream(), mr());
    // Current versions that began before `to`: their TX_TO is NULL.
    std::vector<property_id_t> read{ID_COLUMN, TX_FROM_COLUMN};
    read.insert(read.end(), columns.begin(), columns.end());
    std::vector<std::unique_ptr<cudf::table>> parts;
    parts.push_back(std::move(old));
    for (uint32_t s = 0; s < main.segments.size(); s++) {
        auto rows = readSegmentRows(entry, main, s, read);
        auto begun = compareTime(rows.table->view().column(1), hi, cudf::binary_operator::LESS);
        auto begunFalse = nullIsFalse(begun->view());
        auto kept = cudf::apply_boolean_mask(rows.table->view(), begunFalse->view(), gpu::stream(), mr());
        auto cols = kept->release();
        std::vector<std::unique_ptr<cudf::column>> out;
        out.push_back(idsToOffsets(cols[0]->view()));
        out.push_back(std::move(cols[1]));
        out.push_back(constantColumn(Value::null(timeType()), timeType(), out[0]->size()));
        for (size_t c = 2; c < cols.size(); c++) {
            out.push_back(std::move(cols[c]));
        }
        parts.push_back(std::make_unique<cudf::table>(std::move(out)));
    }
    std::vector<cudf::table_view> views;
    for (auto& p : parts) {
        views.push_back(p->view());
    }
    auto all = views.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream(), mr());
    std::vector<int> keys{0, 1};
    Chunk chunk;
    // Hidden columns last, as documented.
    auto sorted = cudf::sort_by_key(all->view(), all->view().select(keys), {}, {}, gpu::stream(), mr());
    auto cols = sorted->release();
    std::vector<std::unique_ptr<cudf::column>> out;
    for (size_t c = 0; c < columns.size(); c++) {
        out.push_back(std::move(cols[c + 3]));
        chunk.names.push_back(columnName(entry, columns[c]));
        chunk.types.push_back(columnType(entry, columns[c]));
    }
    out.push_back(std::move(cols[0]));
    chunk.names.push_back("_ENTITY");
    chunk.types.push_back(TypeID::INT64);
    out.push_back(std::move(cols[1]));
    chunk.names.push_back("_TX_FROM");
    chunk.types.push_back(timeType());
    out.push_back(std::move(cols[2]));
    chunk.names.push_back("_TX_TO");
    chunk.types.push_back(timeType());
    chunk.table = std::make_unique<cudf::table>(std::move(out));
    return chunk;
}

Chunk Transaction::changesBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from,
    int64_t to) const {
    auto& entry = entryOf(catalog(), table);
    // Every version alive at some point of (from, to]: rows of one entity are consecutive and ordered.
    auto versions = versionsBetween(table, columns, from, to == INT64_MAX ? std::nullopt : std::optional<int64_t>(to + 1));
    auto v = versions.table->view();
    auto n = v.num_rows();
    auto numCols = v.num_columns();
    auto entity = v.column(numCols - 3);
    auto txFrom = v.column(numCols - 2);
    auto txTo = v.column(numCols - 1);
    Chunk chunk;
    for (auto c : columns) {
        chunk.names.push_back(columnName(entry, c));
        chunk.types.push_back(columnType(entry, c));
    }
    chunk.names.insert(chunk.names.end(), {"_CHANGE", "_COMMIT_TS", "_ENTITY"});
    chunk.types.push_back(TypeID::STRING);
    chunk.types.push_back(timeType());
    chunk.types.push_back(TypeID::INT64);
    std::vector<int> valueCols;
    for (size_t c = 0; c < columns.size(); c++) {
        valueCols.push_back(static_cast<int>(c));
    }
    auto empty = [&] {
        std::vector<std::unique_ptr<cudf::column>> out;
        for (size_t i = 0; i < chunk.types.size(); i++) {
            out.push_back(constantColumn(Value::null(chunk.types[i]), chunk.types[i], 0));
        }
        return std::make_unique<cudf::table>(std::move(out));
    };
    if (n == 0) {
        chunk.table = empty();
        return chunk;
    }
    // A version has a predecessor when the previous row of the entity ended exactly when it began,
    // a successor when the next row began exactly when it ended.
    auto samePrev = [&] {
        cudf::numeric_scalar<int64_t> none(-1, true, gpu::stream(), mr());
        auto shifted = cudf::shift(entity, 1, none, gpu::stream(), mr());
        return cudf::binary_operation(entity, shifted->view(), cudf::binary_operator::EQUAL, BOOL8,
            gpu::stream(), mr());
    }();
    auto sameNext = [&] {
        cudf::numeric_scalar<int64_t> none(-1, true, gpu::stream(), mr());
        auto shifted = cudf::shift(entity, -1, none, gpu::stream(), mr());
        return cudf::binary_operation(entity, shifted->view(), cudf::binary_operator::EQUAL, BOOL8,
            gpu::stream(), mr());
    }();
    auto noTime = timeScalar(INT64_MIN);
    auto prevTo = cudf::shift(txTo, 1, *noTime, gpu::stream(), mr());
    auto nextFrom = cudf::shift(txFrom, -1, *noTime, gpu::stream(), mr());
    auto hasPrev = [&] {
        auto eq = cudf::binary_operation(prevTo->view(), txFrom, cudf::binary_operator::EQUAL, BOOL8, gpu::stream(), mr());
        auto f = nullIsFalse(eq->view());
        return logicalAnd(samePrev->view(), f->view());
    }();
    auto hasNext = [&] {
        auto eq = cudf::binary_operation(nextFrom->view(), txTo, cudf::binary_operator::EQUAL, BOOL8, gpu::stream(), mr());
        auto f = nullIsFalse(eq->view());
        return logicalAnd(sameNext->view(), f->view());
    }();
    // Versions beginning in (from, to]: an insert or an update.
    auto afterFrom = compareTime(txFrom, from, cudf::binary_operator::GREATER);
    auto byTo = compareTime(txFrom, to, cudf::binary_operator::LESS_EQUAL);
    auto begin = logicalAnd(afterFrom->view(), byTo->view());
    begin = nullIsFalse(begin->view());
    // Versions ending in (from, to] without a successor: a delete.
    auto endAfter = compareTime(txTo, from, cudf::binary_operator::GREATER);
    auto endBy = compareTime(txTo, to, cudf::binary_operator::LESS_EQUAL);
    auto end = logicalAnd(endAfter->view(), endBy->view());
    end = nullIsFalse(end->view());
    auto noNext = logicalNot(hasNext->view());
    end = logicalAnd(end->view(), noNext->view());

    cudf::string_scalar ins("insert", true, gpu::stream(), mr());
    cudf::string_scalar upd("update", true, gpu::stream(), mr());
    cudf::string_scalar del("delete", true, gpu::stream(), mr());
    auto kindBegin = cudf::copy_if_else(upd, ins, hasPrev->view(), gpu::stream(), mr());
    auto kindEnd = cudf::make_column_from_scalar(del, n, gpu::stream(), mr());
    auto pieces = [&](const cudf::column_view& kind, const cudf::column_view& ts, const cudf::column_view& mask) {
        std::vector<cudf::column_view> cols;
        for (auto c : valueCols) {
            cols.push_back(v.column(c));
        }
        cols.push_back(kind);
        cols.push_back(ts);
        cols.push_back(entity);
        return cudf::apply_boolean_mask(cudf::table_view(cols), mask, gpu::stream(), mr());
    };
    auto a = pieces(kindBegin->view(), txFrom, begin->view());
    auto b = pieces(kindEnd->view(), txTo, end->view());
    auto all = cudf::concatenate(std::vector<cudf::table_view>{a->view(), b->view()}, gpu::stream(), mr());
    auto keyCols = static_cast<int>(valueCols.size());
    std::vector<int> keys{keyCols + 1, keyCols + 2};
    chunk.table = cudf::sort_by_key(all->view(), all->view().select(keys), {}, {}, gpu::stream(), mr());
    return chunk;
}

} // namespace creekdb::storage
