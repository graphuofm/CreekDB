// Valid-time writes (guide/10 §5 TU): versions are rows; a WITHOUT OVERLAPS node table holds one row
// per (key, version) with pairwise disjoint [valid_from, valid_to). Everything runs as batched GPU
// operations over all affected rows at once.
#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/unary.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>

#include "common/gpu.h"
#include "storage/column_util.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/temporal_store.h"
#include "storage/transaction.h"
#include "storage/value_column.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

std::unique_ptr<cudf::scalar> scalarOf(const Value& v, const LogicalType& type) {
    auto col = valuesToColumn({v}, type);
    return cudf::get_element(col->view(), 0, gpu::stream(), mr());
}

// The largest / smallest value of a valid-time column type (+/- infinity).
Value boundValue(const LogicalType& type, bool max) {
    switch (type.id()) {
    case TypeID::INT8: return Value::fixed(type, max ? INT8_MAX : INT8_MIN);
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

// A bound of a valid-time column as a number, for ordering (the same width rules as boundValue).
__int128 timeOrdinal(const Value& v) {
    switch (v.type().id()) {
    case TypeID::INT8: return v.get<int8_t>();
    case TypeID::INT16: return v.get<int16_t>();
    case TypeID::INT32:
    case TypeID::DATE: return v.get<int32_t>();
    case TypeID::UINT8: return v.get<uint8_t>();
    case TypeID::UINT16: return v.get<uint16_t>();
    case TypeID::UINT32: return v.get<uint32_t>();
    case TypeID::UINT64: return v.get<uint64_t>();
    default: return v.get<int64_t>();
    }
}

std::unique_ptr<cudf::column> compare(const cudf::column_view& a, const cudf::scalar& b,
    cudf::binary_operator op) {
    return cudf::binary_operation(a, b, op, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(),
        mr());
}

std::unique_ptr<cudf::column> both(const cudf::column_view& a, const cudf::column_view& b) {
    return cudf::binary_operation(a, b, cudf::binary_operator::LOGICAL_AND,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
}

std::unique_ptr<cudf::column> compareColumns(const cudf::column_view& a, const cudf::column_view& b,
    cudf::binary_operator op) {
    return cudf::binary_operation(a, b, op, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
}

bool anyTrue(const cudf::column_view& mask) {
    if (mask.size() == 0) {
        return false;
    }
    auto agg = cudf::make_any_aggregation<cudf::reduce_aggregation>();
    auto r = cudf::reduce(mask, *agg, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
    auto& s = static_cast<cudf::numeric_scalar<bool>&>(*r);
    return s.is_valid(gpu::stream()) && s.value(gpu::stream());
}

} // namespace

std::unique_ptr<cudf::table> Transaction::lookupPrimaryKeyAll(table_id_t nodeTable,
    const cudf::column_view& keys) const {
    auto& entry = catalog().getTable(nodeTable);
    if (!entry.isNode()) {
        throw RuntimeException(entry.name + " is not a node table.");
    }
    auto index = primaryKeyIndex(entry, tableData(nodeTable));
    auto m = keys.size();
    auto empty = [&] {
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32}, 0));
        cols.push_back(sequenceColumn(0, 0));
        return std::make_unique<cudf::table>(std::move(cols));
    };
    if (m == 0 || index->keys->size() == 0) {
        return empty();
    }
    cudf::table_view hay({index->keys->view()});
    cudf::table_view needles({keys});
    auto lb = cudf::lower_bound(hay, needles, {cudf::order::ASCENDING}, {cudf::null_order::AFTER},
        gpu::stream(), mr());
    auto ub = cudf::upper_bound(hay, needles, {cudf::order::ASCENDING}, {cudf::null_order::AFTER},
        gpu::stream(), mr());
    auto counts = cudf::binary_operation(ub->view(), lb->view(), cudf::binary_operator::SUB,
        cudf::data_type{cudf::type_id::INT32}, gpu::stream(), mr());
    // Rows whose key is NULL match nothing.
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream(), mr());
    counts = cudf::replace_nulls(counts->view(), zero, gpu::stream(), mr());
    auto sumAgg = cudf::make_sum_aggregation<cudf::scan_aggregation>();
    auto inclusive = cudf::scan(counts->view(), *sumAgg, cudf::scan_type::INCLUSIVE,
        cudf::null_policy::EXCLUDE, gpu::stream(), mr());
    auto starts = cudf::binary_operation(inclusive->view(), counts->view(),
        cudf::binary_operator::SUB, cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
    auto lb64 = cudf::cast(lb->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
    auto row = cudf::cast(sequenceColumn(0, m)->view(), cudf::data_type{cudf::type_id::INT32},
        gpu::stream(), mr());
    auto repeated = cudf::repeat(cudf::table_view({row->view(), lb64->view(), starts->view()}),
        counts->view(), gpu::stream(), mr());
    auto total = repeated->num_rows();
    if (total == 0) {
        return empty();
    }
    auto iota = sequenceColumn(0, total);
    auto rank = cudf::binary_operation(iota->view(), repeated->view().column(2),
        cudf::binary_operator::SUB, cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
    auto pos = cudf::binary_operation(repeated->view().column(1), rank->view(),
        cudf::binary_operator::ADD, cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
    auto offsets = cudf::gather(cudf::table_view({index->offsets->view()}), pos->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(std::make_unique<cudf::column>(repeated->view().column(0), gpu::stream(), mr()));
    cols.push_back(std::move(offsets->release()[0]));
    return std::make_unique<cudf::table>(std::move(cols));
}

std::shared_ptr<const cudf::column> Transaction::versionRepresentatives(table_id_t nodeTable) const {
    auto& entry = catalog().getTable(nodeTable);
    if (!entry.isNode() || !entry.temporal.withoutOverlaps) {
        return nullptr;
    }
    auto& data = tableData(nodeTable);
    auto index = primaryKeyIndex(entry, data);
    std::lock_guard lock(data.cacheMutex);
    if (data.versionRepresentatives) {
        return data.versionRepresentatives;
    }
    gpu::QueryMemoryScope shared(nullptr); // OPS-06, audit X-4: built for every reader, not the statement's memory
    auto own = sequenceColumn(0, rowsInOneColumn(data.numOffsets, "the version index of " + entry.name));
    std::shared_ptr<const cudf::column> result;
    if (index->keys->size() == 0) {
        result = std::move(own);
    } else {
        // The index is sorted by (key, start): each key's first entry is its first version.
        auto first = cudf::lower_bound(cudf::table_view({index->keys->view()}), cudf::table_view({index->keys->view()}),
            {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
        auto firstOffsets = cudf::gather(cudf::table_view({index->offsets->view()}), first->view(),
            cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
        auto scattered = cudf::scatter(firstOffsets->view(), index->offsets->view(), cudf::table_view({own->view()}),
            gpu::stream(), mr());
        result = std::move(scattered->release()[0]);
    }
    gpu::stream().sync(); // other connections read it on their own streams
    data.versionRepresentatives = result;
    return result;
}

void Transaction::checkNoOverlap(table_id_t nodeTable, const cudf::column_view& keys) const {
    auto& entry = catalog().getTable(nodeTable);
    auto& t = entry.temporal;
    auto distinct = cudf::distinct(cudf::table_view({keys}), {0},
        cudf::duplicate_keep_option::KEEP_ANY, cudf::null_equality::EQUAL,
        cudf::nan_equality::ALL_EQUAL, gpu::stream(), mr());
    auto versions = lookupPrimaryKeyAll(nodeTable, distinct->view().column(0));
    if (versions->num_rows() < 2) {
        return;
    }
    auto rows = gather(nodeTable, versions->view().column(1), {entry.primaryKey, t.validFrom,
                                                                  t.validTo});
    auto& vtType = entry.findProperty(t.validTo)->type;
    auto vfMin = scalarOf(boundValue(vtType, false), vtType);
    auto vtMax = scalarOf(boundValue(vtType, true), vtType);
    auto v = rows.table->view();
    auto vf = cudf::replace_nulls(v.column(1), *vfMin, gpu::stream(), mr());
    auto vt = cudf::replace_nulls(v.column(2), *vtMax, gpu::stream(), mr());
    auto sorted = cudf::sort(cudf::table_view({v.column(0), vf->view(), vt->view()}), {}, {},
        gpu::stream(), mr());
    auto k = sorted->num_rows();
    auto s = sorted->view();
    auto prev = cudf::slice(s, {0, k - 1}, gpu::stream())[0];
    auto next = cudf::slice(s, {1, k}, gpu::stream())[0];
    auto sameKey = cudf::binary_operation(prev.column(0), next.column(0),
        cudf::binary_operator::EQUAL, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
    auto overlaps = cudf::binary_operation(prev.column(2), next.column(1),
        cudf::binary_operator::GREATER, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
    auto bad = both(sameKey->view(), overlaps->view());
    if (anyTrue(bad->view())) {
        auto hits = cudf::apply_boolean_mask(cudf::table_view({prev.column(0)}), bad->view(),
            gpu::stream(), mr());
        auto key = columnValue(hits->view().column(0), entry.primaryKeyProperty().type, 0);
        throw RuntimeException("Primary key value " + key.toString() + " of " + entry.name +
                               " has versions with overlapping valid times, which violates "
                               "WITHOUT OVERLAPS.");
    }
}

bool Transaction::onePerInstant(table_id_t relConnection, const cudf::column_view& nodes, bool bySrc,
    const cudf::table_view* pending) const {
    auto& entry = entryOf(catalog(), relConnection);
    auto& t = entry.temporal;
    auto& type = entry.findProperty(t.validFrom)->type;
    std::vector<cudf::table_view> parts;
    Chunk stored;
    std::unique_ptr<cudf::column> ends;
    auto touching = relsTouching(entry, tableData(relConnection), nodes, bySrc, segmentSizeLog2());
    if (touching->size() > 0) {
        stored = gather(relConnection, touching->view(), {bySrc ? SRC_COLUMN : DST_COLUMN, t.validFrom, t.validTo});
        auto v = stored.table->view();
        ends = toOffsets(v.column(0));
        parts.push_back(cudf::table_view({ends->view(), v.column(1), v.column(2)}));
    }
    if (pending && pending->num_rows() > 0) {
        parts.push_back(*pending);
    }
    if (parts.empty()) {
        return true;
    }
    auto all = cudf::concatenate(parts, gpu::stream(), mr());
    // A NULL start is never valid (V20); an open end is +infinity; an empty period holds at no instant.
    auto started = cudf::drop_nulls(all->view(), {1}, gpu::stream(), mr());
    auto hi = scalarOf(boundValue(type, true), type);
    auto to = cudf::replace_nulls(started->view().column(2), *hi, gpu::stream(), mr());
    auto real = compareColumns(started->view().column(1), to->view(), cudf::binary_operator::LESS);
    auto rows = cudf::apply_boolean_mask(cudf::table_view({started->view().column(0), started->view().column(1), to->view()}),
        real->view(), gpu::stream(), mr());
    auto k = rows->num_rows();
    if (k < 2) {
        return true;
    }
    // By (node, start): two rels of a node overlap somewhere exactly if two neighbours in this order do.
    auto sorted = cudf::sort(rows->view(), {}, {}, gpu::stream(), mr());
    auto prev = cudf::slice(sorted->view(), {0, k - 1}, gpu::stream())[0];
    auto next = cudf::slice(sorted->view(), {1, k}, gpu::stream())[0];
    auto sameNode = compareColumns(prev.column(0), next.column(0), cudf::binary_operator::EQUAL);
    auto overlaps = compareColumns(prev.column(2), next.column(1), cudf::binary_operator::GREATER);
    return !anyTrue(both(sameNode->view(), overlaps->view())->view());
}

void Transaction::updatePortion(table_id_t table, const cudf::column_view& rows,
    property_id_t property, const cudf::column_view& values, const Value& from, const Value& to) {
    portion(table, rows, property, &values, from, to);
}

void Transaction::deletePortion(table_id_t table, const cudf::column_view& rows, const Value& from,
    const Value& to) {
    portion(table, rows, catalog::INVALID_PROPERTY_ID, nullptr, from, to);
}

void Transaction::portion(table_id_t table, const cudf::column_view& rows, property_id_t property,
    const cudf::column_view* values, const Value& from, const Value& to) {
    requireWrite();
    auto& entry = entryOf(catalog(), table);
    auto& t = entry.temporal;
    if (!t.hasValidTime()) {
        throw RuntimeException("Table " + entry.name + " has no VALID TIME.");
    }
    if (values && (property == t.validFrom || property == t.validTo)) {
        throw RuntimeException("FOR PORTION OF cannot set the valid-time columns themselves.");
    }
    if (values && values->size() != rows.size()) {
        throw InternalException("updatePortion: rows and values differ in length");
    }
    auto& timeType = entry.findProperty(t.validFrom)->type;
    if (from.isNull()) {
        throw RuntimeException("FOR PORTION OF needs a start time.");
    }
    if (!to.isNull() && timeOrdinal(to) <= timeOrdinal(from)) { // the binder checks this; constants too
        throw RuntimeException("FOR PORTION OF VALID TIME: FROM must be before TO.");
    }
    auto sp = savepoint();
    try {
        auto& data = tableData(table);
        auto offsets = toOffsets(rows);
        checkRange(offsets->view(), data.numOffsets, "table " + entry.name);
        auto [sorted, idx] = dedupLast(offsets->view());
        if (sorted->size() == 0) {
            return;
        }
        auto live = liveAt(data, sorted->view(), segmentSizeLog2());
        auto liveRows = cudf::apply_boolean_mask(cudf::table_view({sorted->view(), idx->view()}),
            live->view(), gpu::stream(), mr());
        auto offs = liveRows->view().column(0);
        auto times = gather(table, offs, {t.validFrom, t.validTo});
        auto vfRaw = times.table->view().column(0);
        auto vtRaw = times.table->view().column(1);
        auto minS = scalarOf(boundValue(timeType, false), timeType);
        auto maxS = scalarOf(boundValue(timeType, true), timeType);
        auto vf = cudf::replace_nulls(vfRaw, *minS, gpu::stream(), mr());
        auto vt = cudf::replace_nulls(vtRaw, *maxS, gpu::stream(), mr());
        auto fromS = scalarOf(from, timeType);
        auto toS = to.isNull() ? scalarOf(boundValue(timeType, true), timeType) : scalarOf(to, timeType);
        // Versions whose [vf, vt) meets [from, to). A NULL start is never valid (V20), so no portion
        // of it exists: the row is left as it is instead of being materialised from -infinity (W6).
        auto overlap = both(both(compare(vf->view(), *toS, cudf::binary_operator::LESS)->view(),
                                compare(vt->view(), *fromS, cudf::binary_operator::GREATER)->view())
                                ->view(),
            cudf::is_valid(vfRaw, gpu::stream(), mr())->view());
        auto hit = cudf::apply_boolean_mask(cudf::table_view({offs, liveRows->view().column(1),
                                                vf->view(), vt->view(), vtRaw}),
            overlap->view(), gpu::stream(), mr());
        if (hit->num_rows() == 0) {
            return;
        }
        auto h = hit->view();
        auto offsO = h.column(0), idxO = h.column(1), vfO = h.column(2), vtO = h.column(3),
             vtRawO = h.column(4);
        auto left = compare(vfO, *fromS, cudf::binary_operator::LESS);
        auto right = compare(vtO, *toS, cudf::binary_operator::GREATER);
        if (entry.isNode() && !t.withoutOverlaps) {
            // V24: a plain primary key holds one row per key, and the part of a row outside the
            // portion would be a second row of its key. Refused here, before the first write
            // (the insert of that piece used to fail with "duplicated primary key").
            auto outside = cudf::binary_operation(left->view(), right->view(), cudf::binary_operator::LOGICAL_OR,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
            if (anyTrue(outside->view())) {
                auto split = cudf::apply_boolean_mask(cudf::table_view({offsO}), outside->view(), gpu::stream(), mr());
                auto keys = gather(table, cudf::slice(split->view().column(0), {0, 1}, gpu::stream())[0], {entry.primaryKey});
                auto& pk = entry.primaryKeyProperty();
                throw RuntimeException(
                    "FOR PORTION OF VALID TIME covers only part of the valid time of the row with primary key " +
                    columnValue(keys.table->view().column(0), pk.type, 0).toString() + " of " + entry.name +
                    ": the rest would be a second row of that key, and " + entry.name +
                    " has a plain primary key (one row per key). Declare PRIMARY KEY(" + pk.name +
                    ") WITHOUT OVERLAPS to keep several versions of a key, or give a portion that covers the "
                    "whole valid time of the row.");
            }
        }
        // The pieces outside the portion, as full copies of the rows.
        auto layout = storedColumns(catalog(), table);
        std::vector<property_id_t> layoutIds;
        for (auto& c : layout) {
            layoutIds.push_back(c.id);
        }
        auto full = gather(table, offsO, layoutIds);
        auto leftRows = cudf::apply_boolean_mask(full.table->view(), left->view(), gpu::stream(),
            mr());
        auto rightRows = cudf::apply_boolean_mask(full.table->view(), right->view(), gpu::stream(),
            mr());
        // The portion itself: [max(vf, from), min(vt, to)) in place.
        auto newVf = cudf::copy_if_else(*fromS, vfO, left->view(), gpu::stream(), mr());
        auto newVt = cudf::copy_if_else(*toS, vtRawO, right->view(), gpu::stream(), mr());
        updateProperty(table, offsO, t.validFrom, newVf->view());
        updateProperty(table, offsO, t.validTo, newVt->view());
        // Insert the outside pieces: left ends at from, right starts at to.
        auto insertPieces = [&](cudf::table_view piece, property_id_t replaced,
                                const cudf::scalar& value) -> std::unique_ptr<cudf::column> {
            if (piece.num_rows() == 0) {
                return sequenceColumn(0, 0);
            }
            std::vector<std::unique_ptr<cudf::column>> owned;
            std::vector<cudf::column_view> cols;
            std::vector<property_id_t> props;
            cudf::column_view src, dst;
            for (size_t i = 0; i < layout.size(); i++) {
                auto id = layout[i].id;
                if (id == TX_FROM_COLUMN || id == TX_VERSION_COLUMN) {
                    continue; // a new row: its own version
                }
                if (id == SRC_COLUMN) {
                    src = piece.column(static_cast<int>(i));
                    continue;
                }
                if (id == DST_COLUMN) {
                    dst = piece.column(static_cast<int>(i));
                    continue;
                }
                props.push_back(id);
                if (id == replaced) {
                    owned.push_back(cudf::make_column_from_scalar(value, piece.num_rows(),
                        gpu::stream(), mr()));
                    cols.push_back(owned.back()->view());
                } else {
                    cols.push_back(piece.column(static_cast<int>(i)));
                }
            }
            if (entry.isNode()) {
                return insertNodes(table, props, cudf::table_view(cols));
            }
            return insertRelsRaw(table, src, dst, props, cudf::table_view(cols));
        };
        auto leftOffsets = insertPieces(leftRows->view(), t.validTo, *fromS);
        storageCrashPoint("portion_split");
        auto rightOffsets = insertPieces(rightRows->view(), t.validFrom, *toS);
        if (entry.isNode()) {
            // The rels of the split rows follow the parts (TD-05).
            auto pieceRows = [&](const cudf::column_view& mask) {
                return cudf::apply_boolean_mask(cudf::table_view({offsO, vfO, vtO}), mask, gpu::stream(), mr());
            };
            auto l = pieceRows(left->view());
            auto r = pieceRows(right->view());
            auto lEnd = cudf::make_column_from_scalar(*fromS, l->num_rows(), gpu::stream(), mr());
            auto rStart = cudf::make_column_from_scalar(*toS, r->num_rows(), gpu::stream(), mr());
            auto midFrom = cudf::copy_if_else(*fromS, vfO, left->view(), gpu::stream(), mr());
            auto midTo = cudf::copy_if_else(*toS, vtO, right->view(), gpu::stream(), mr());
            splitRels(table, SplitPiece{l->view().column(0), leftOffsets->view(), l->view().column(1), lEnd->view()},
                SplitPiece{r->view().column(0), rightOffsets->view(), rStart->view(), r->view().column(2)},
                SplitPiece{offsO, offsO, midFrom->view(), midTo->view()}, values == nullptr);
        }
        if (values) {
            auto vals = cudf::gather(cudf::table_view({*values}), idxO,
                cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
            updateProperty(table, offsO, property, vals->view().column(0));
        } else if (entry.isNode()) {
            deleteNodes(table, offsO, false);
        } else {
            deleteRels(table, offsO);
        }
    } catch (...) {
        rollbackTo(sp); // TV-03: the split is all or nothing
        throw;
    }
}

// ---------------------------------------------------------------- constraints at commit (TV-06)

void Transaction::checkTemporalConstraints() const {
    // WITHOUT OVERLAPS after plain SETs of the valid-time columns (inserts and FOR PORTION OF have
    // checked already). In an explicit transaction a key may pass through overlapping states.
    if (tracks_) {
        for (auto& [table, track] : *tracks_) {
            if (!state_->tables.count(table)) {
                continue;
            }
            auto& entry = entryOf(catalog(), table);
            if (!entry.temporal.withoutOverlaps) {
                continue;
            }
            std::vector<cudf::column_view> rows;
            for (auto c : {entry.temporal.validFrom, entry.temporal.validTo}) {
                auto it = track.updated.find(c);
                if (it != track.updated.end()) {
                    for (auto& l : it->second) {
                        rows.push_back(l->view());
                    }
                }
            }
            if (rows.empty()) {
                continue;
            }
            auto merged = cudf::concatenate(rows, gpu::stream(), mr());
            auto keys = gather(table, merged->view(), {entry.primaryKey});
            checkNoOverlap(table, keys.table->view().column(0));
        }
    }
    // V25: the same for the ONE side of a rel table, whose rels at a node are disjoint in valid time.
    if (tracks_) {
        for (auto& [table, track] : *tracks_) {
            if (!state_->tables.count(table)) {
                continue;
            }
            auto& entry = entryOf(catalog(), table);
            if (!entry.isRel() || !entry.temporal.hasValidTime() ||
                (entry.srcMultiplicity != catalog::Multiplicity::ONE && entry.dstMultiplicity != catalog::Multiplicity::ONE)) {
                continue;
            }
            std::vector<cudf::column_view> rows;
            for (auto c : {entry.temporal.validFrom, entry.temporal.validTo}) {
                auto it = track.updated.find(c);
                if (it != track.updated.end()) {
                    for (auto& l : it->second) {
                        rows.push_back(l->view());
                    }
                }
            }
            if (rows.empty()) {
                continue;
            }
            auto merged = cudf::concatenate(rows, gpu::stream(), mr());
            auto ends = gather(table, merged->view(), {SRC_COLUMN, DST_COLUMN});
            for (int side = 0; side < 2; side++) {
                if ((side == 0 ? entry.dstMultiplicity : entry.srcMultiplicity) != catalog::Multiplicity::ONE) {
                    continue;
                }
                auto nodes = toOffsets(ends.table->view().column(side));
                if (!onePerInstant(table, nodes->view(), side == 0, nullptr)) {
                    throw RuntimeException("The valid times of " + entry.name + " (" + entry.multiplicityString() +
                                           ") would give a node more than one neighbour in the " +
                                           (side == 0 ? "forward" : "backward") + " direction at the same valid time.");
                }
            }
        }
    }
    // Temporal referential integrity: any change to the rels or to their end nodes can break it.
    auto changed = [&](table_id_t id) {
        auto a = state_->tables.find(id);
        auto b = snapshot_->tables.find(id);
        if (a == state_->tables.end() || b == snapshot_->tables.end()) {
            return a != state_->tables.end() || b != snapshot_->tables.end();
        }
        return a->second != b->second;
    };
    for (auto rel : catalog().relTables()) {
        if (!rel->temporal.enforceReferentialIntegrity) {
            continue;
        }
        for (auto& conn : rel->connections) {
            if (changed(conn.id) || changed(conn.src) || changed(conn.dst)) {
                checkRelsWithinEndpoints(*rel, conn);
            }
        }
    }
}

void Transaction::checkRelsWithinEndpoints(const catalog::TableEntry& rel,
    const catalog::RelConnection& conn) const {
    auto& t = rel.temporal;
    auto& type = rel.findProperty(t.validFrom)->type;
    auto lo = scalarOf(boundValue(type, false), type);
    auto hi = scalarOf(boundValue(type, true), type);
    for (uint32_t s = 0; s < numSegments(conn.id); s++) {
        auto rows = readSegment(conn.id, s, {SRC_COLUMN, DST_COLUMN, t.validFrom, t.validTo});
        if (rows.numRows() == 0) {
            continue;
        }
        auto v = rows.table->view();
        auto from = cudf::replace_nulls(v.column(2), *lo, gpu::stream(), mr());
        auto to = cudf::replace_nulls(v.column(3), *hi, gpu::stream(), mr());
        for (int side = 0; side < 2; side++) {
            auto node = side == 0 ? conn.src : conn.dst;
            auto& nodeEntry = catalog().getTable(node);
            if (!nodeEntry.temporal.hasValidTime()) {
                continue;
            }
            auto& nodeType = nodeEntry.findProperty(nodeEntry.temporal.validFrom)->type;
            if (nodeType != type) {
                throw RuntimeException("The valid times of " + rel.name + " and " + nodeEntry.name +
                                       " have different types.");
            }
            auto ends = gather(node, v.column(side), {nodeEntry.temporal.validFrom, nodeEntry.temporal.validTo});
            auto nodeFrom = cudf::replace_nulls(ends.table->view().column(0), *lo, gpu::stream(), mr());
            auto nodeTo = cudf::replace_nulls(ends.table->view().column(1), *hi, gpu::stream(), mr());
            auto before = cudf::binary_operation(from->view(), nodeFrom->view(), cudf::binary_operator::LESS,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
            auto after = cudf::binary_operation(to->view(), nodeTo->view(), cudf::binary_operator::GREATER,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
            auto bad = cudf::binary_operation(before->view(), after->view(), cudf::binary_operator::LOGICAL_OR,
                cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
            if (anyTrue(bad->view())) {
                throw RuntimeException("A relationship of " + rel.name + " is valid outside the valid time of its " +
                                       (side == 0 ? "FROM" : "TO") + " node in " + nodeEntry.name +
                                       ", which violates its temporal integrity.");
            }
        }
    }
}

// ---------------------------------------------------------------- rels of keyed versions (TD-05)

namespace {

// How a rel relates to the versions of an end node.
struct RelTime {
    bool valid = false, event = false;
    property_id_t from = catalog::INVALID_PROPERTY_ID, to = catalog::INVALID_PROPERTY_ID;
};

RelTime relTimeOf(const catalog::TableEntry& rel, const LogicalType& nodeType) {
    RelTime r;
    auto& t = rel.temporal;
    if (t.hasValidTime() && rel.findProperty(t.validFrom)->type == nodeType) {
        r.valid = true;
        r.from = t.validFrom;
        r.to = t.validTo;
    } else if (t.hasEventTime() && rel.findProperty(t.eventTime)->type == nodeType) {
        r.event = true;
        r.from = t.eventTime;
    }
    return r;
}

// Rows of `rel` (from, to with sentinels) that overlap the part [pf, pt) of the end node.
std::unique_ptr<cudf::column> overlapsPart(const RelTime& r, const cudf::column_view& from,
    const cudf::column_view& to, const cudf::column_view& pf, const cudf::column_view& pt) {
    if (r.valid) {
        return both(compareColumns(from, pt, cudf::binary_operator::LESS)->view(),
            compareColumns(to, pf, cudf::binary_operator::GREATER)->view());
    }
    // An event belongs to the part holding its time; one without a time goes with every part.
    auto within = both(compareColumns(pf, from, cudf::binary_operator::LESS_EQUAL)->view(),
        compareColumns(from, pt, cudf::binary_operator::LESS)->view());
    cudf::numeric_scalar<bool> keep(true, true, gpu::stream(), mr());
    return cudf::replace_nulls(within->view(), keep, gpu::stream(), mr());
}

std::unique_ptr<cudf::column> maxOf(const cudf::column_view& a, const cudf::column_view& b) {
    auto mask = compareColumns(a, b, cudf::binary_operator::GREATER);
    return cudf::copy_if_else(a, b, mask->view(), gpu::stream(), mr());
}

std::unique_ptr<cudf::column> minOf(const cudf::column_view& a, const cudf::column_view& b) {
    auto mask = compareColumns(a, b, cudf::binary_operator::LESS);
    return cudf::copy_if_else(a, b, mask->view(), gpu::stream(), mr());
}

// The sentinel for +infinity back to NULL.
std::unique_ptr<cudf::column> unbounded(const cudf::column_view& to, const cudf::scalar& hi) {
    cudf::numeric_scalar<bool> no(false, true, gpu::stream(), mr());
    auto finite = cudf::binary_operation(to, hi, cudf::binary_operator::NOT_EQUAL,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
    auto nullScalar = cudf::make_default_constructed_scalar(to.type(), gpu::stream(), mr());
    nullScalar->set_valid_async(false, gpu::stream());
    return cudf::copy_if_else(to, *nullScalar, finite->view(), gpu::stream(), mr());
}

} // namespace

std::unique_ptr<cudf::column> Transaction::insertRelsOverVersions(table_id_t relConnection,
    const cudf::column_view& src, const cudf::column_view& dst, const std::vector<property_id_t>& properties,
    const cudf::table_view& columns) {
    auto& entry = entryOf(catalog(), relConnection);
    auto conn = *entry.findConnection(relConnection);
    auto n = src.size();
    if (src.null_count() > 0 || dst.null_count() > 0) {
        throw RuntimeException("Cannot insert a rel with a NULL endpoint into " + entry.name + ".");
    }
    auto srcOff = toOffsets(src);
    auto dstOff = toOffsets(dst);
    checkRange(srcOff->view(), tableData(conn.src).numOffsets, "table " + catalog().getTable(conn.src).name);
    checkRange(dstOff->view(), tableData(conn.dst).numOffsets, "table " + catalog().getTable(conn.dst).name);
    // Working table: input position, src, dst, the given properties, then the time columns if not given.
    auto props = properties;
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> cols;
    auto position = sequenceColumn(0, n);
    cols.push_back(position->view());
    cols.push_back(srcOff->view());
    cols.push_back(dstOff->view());
    for (int i = 0; i < columns.num_columns(); i++) {
        cols.push_back(columns.column(i));
    }
    for (auto p : {entry.temporal.validFrom, entry.temporal.validTo}) {
        if (p != catalog::INVALID_PROPERTY_ID && std::find(props.begin(), props.end(), p) == props.end()) {
            auto& def = *entry.findProperty(p);
            owned.push_back(constantColumn(def.defaultValue, def.type, n));
            cols.push_back(owned.back()->view());
            props.push_back(p);
        }
    }
    auto indexOf = [&](property_id_t p) {
        return static_cast<int>(std::find(props.begin(), props.end(), p) - props.begin()) + 3;
    };
    auto rows = std::make_unique<cudf::table>(cudf::table_view(cols), gpu::stream(), mr());
    for (int side = 0; side < 2; side++) {
        auto node = side == 0 ? conn.src : conn.dst;
        auto& nodeEntry = catalog().getTable(node);
        if (!nodeEntry.temporal.withoutOverlaps) {
            continue;
        }
        auto& t = nodeEntry.temporal;
        auto& nodeType = nodeEntry.findProperty(t.validFrom)->type;
        auto v = rows->view();
        auto lo = scalarOf(boundValue(nodeType, false), nodeType);
        auto hi = scalarOf(boundValue(nodeType, true), nodeType);
        auto keys = gather(node, v.column(1 + side), {nodeEntry.primaryKey});
        auto versions = lookupPrimaryKeyAll(node, keys.table->view().column(0));
        auto rowOf = cudf::cast(versions->view().column(0), cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
        auto versionOffsets = versions->view().column(1);
        auto versionTimes = gather(node, versionOffsets, {t.validFrom, t.validTo});
        auto nf = cudf::replace_nulls(versionTimes.table->view().column(0), *lo, gpu::stream(), mr());
        auto nt = cudf::replace_nulls(versionTimes.table->view().column(1), *hi, gpu::stream(), mr());
        auto repeated = cudf::gather(v, rowOf->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
        auto rv = repeated->view();
        auto time = relTimeOf(entry, nodeType);
        std::unique_ptr<cudf::column> keep;
        std::unique_ptr<cudf::column> relFrom, relTo;
        if (time.valid) {
            relFrom = cudf::replace_nulls(rv.column(indexOf(time.from)), *lo, gpu::stream(), mr());
            relTo = cudf::replace_nulls(rv.column(indexOf(time.to)), *hi, gpu::stream(), mr());
            // A NULL start is never valid (V20): such a rel overlaps no version and keeps its
            // endpoint and its NULL start; such a version receives no rel.
            keep = both(both(overlapsPart(time, relFrom->view(), relTo->view(), nf->view(), nt->view())->view(),
                            cudf::is_valid(rv.column(indexOf(time.from)), gpu::stream(), mr())->view())
                            ->view(),
                cudf::is_valid(versionTimes.table->view().column(0), gpu::stream(), mr())->view());
        } else if (time.event) {
            keep = overlapsPart(time, rv.column(indexOf(time.from)), rv.column(indexOf(time.from)), nf->view(), nt->view());
        } else {
            keep = boolColumn(true, rv.num_rows());
        }
        // New working rows: the copies, with this endpoint and the clipped time.
        std::vector<std::unique_ptr<cudf::column>> keepOwned;
        std::vector<cudf::column_view> next;
        std::unique_ptr<cudf::column> clippedFrom, clippedTo;
        if (time.valid) {
            clippedFrom = maxOf(relFrom->view(), nf->view());
            auto m = minOf(relTo->view(), nt->view());
            clippedTo = unbounded(m->view(), *hi);
        }
        for (int c = 0; c < rv.num_columns(); c++) {
            if (c == 1 + side) {
                next.push_back(versionOffsets);
            } else if (time.valid && c == indexOf(time.from)) {
                next.push_back(clippedFrom->view());
            } else if (time.valid && c == indexOf(time.to)) {
                next.push_back(clippedTo->view());
            } else {
                next.push_back(rv.column(c));
            }
        }
        auto copies = cudf::apply_boolean_mask(cudf::table_view(next), keep->view(), gpu::stream(), mr());
        if (entry.temporal.enforceReferentialIntegrity && time.valid) {
            // Every instant of the rel needs a version of the end node (TU-05): the kept versions
            // of one rel must reach both ends and touch each other.
            auto sortedKeys = copies->view().select(std::vector<int>{0, indexOf(time.from)});
            auto ordered = cudf::sort_by_key(copies->view(), sortedKeys, {}, {}, gpu::stream(), mr());
            auto all = cudf::apply_boolean_mask(cudf::table_view({rv.column(0), relFrom->view(), relTo->view()}),
                keep->view(), gpu::stream(), mr());
            auto allSorted = cudf::sort(all->view(), {}, {}, gpu::stream(), mr());
            auto f = cudf::replace_nulls(ordered->view().column(indexOf(time.from)), *lo, gpu::stream(), mr());
            auto e = cudf::replace_nulls(ordered->view().column(indexOf(time.to)), *hi, gpu::stream(), mr());
            auto pos = ordered->view().column(0);
            auto firsts = cudf::stable_distinct(cudf::table_view({pos, f->view(), allSorted->view().column(1)}), {0},
                cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL,
                gpu::stream(), mr());
            auto lasts = cudf::stable_distinct(cudf::table_view({pos, e->view(), allSorted->view().column(2)}), {0},
                cudf::duplicate_keep_option::KEEP_LAST, cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL,
                gpu::stream(), mr());
            bool gap = firsts->num_rows() != n;
            gap = gap || anyTrue(compareColumns(firsts->view().column(1), firsts->view().column(2),
                                     cudf::binary_operator::NOT_EQUAL)->view());
            gap = gap || anyTrue(compareColumns(lasts->view().column(1), lasts->view().column(2),
                                     cudf::binary_operator::NOT_EQUAL)->view());
            auto k = ordered->num_rows();
            if (k > 1) {
                auto samePos = compareColumns(cudf::slice(pos, {0, k - 1}, gpu::stream())[0],
                    cudf::slice(pos, {1, k}, gpu::stream())[0], cudf::binary_operator::EQUAL);
                auto apart = compareColumns(cudf::slice(e->view(), {0, k - 1}, gpu::stream())[0],
                    cudf::slice(f->view(), {1, k}, gpu::stream())[0], cudf::binary_operator::NOT_EQUAL);
                gap = gap || anyTrue(both(samePos->view(), apart->view())->view());
            }
            if (gap) {
                throw RuntimeException("A relationship of " + entry.name + " is valid outside the valid time of its " +
                                       (side == 0 ? "FROM" : "TO") + " node in " + nodeEntry.name +
                                       ", which violates its temporal integrity.");
            }
        }
        // Rows matching no version keep their endpoint: they are in no snapshot.
        auto covered = cudf::contains(copies->view().column(0), v.column(0), gpu::stream(), mr());
        auto rest = cudf::apply_boolean_mask(v, cudf::unary_operation(covered->view(), cudf::unary_operator::NOT,
            gpu::stream(), mr())->view(), gpu::stream(), mr());
        auto merged = rest->num_rows() == 0
                          ? std::move(copies)
                          : cudf::concatenate(std::vector<cudf::table_view>{copies->view(), rest->view()},
                                gpu::stream(), mr());
        auto mv = merged->view();
        rows = cudf::stable_sort_by_key(mv, cudf::table_view({mv.column(0)}), {}, {}, gpu::stream(), mr());
    }
    auto v = rows->view();
    std::vector<cudf::column_view> propViews;
    for (size_t i = 0; i < props.size(); i++) {
        propViews.push_back(v.column(static_cast<int>(i) + 3));
    }
    auto offsets = insertRelsRaw(relConnection, v.column(1), v.column(2), props, cudf::table_view(propViews));
    // The first copy of each input row.
    auto needles = sequenceColumn(0, n);
    auto first = cudf::lower_bound(cudf::table_view({v.column(0)}), cudf::table_view({needles->view()}),
        {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
    auto result = cudf::gather(cudf::table_view({offsets->view()}), first->view(),
        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
    return std::move(result->release()[0]);
}

void Transaction::splitRels(table_id_t nodeTable, const SplitPiece& left, const SplitPiece& right,
    const SplitPiece& middle, bool middleDeleted) {
    auto& nodeEntry = catalog().getTable(nodeTable);
    auto& nodeType = nodeEntry.findProperty(nodeEntry.temporal.validFrom)->type;
    auto lo = scalarOf(boundValue(nodeType, false), nodeType);
    auto hi = scalarOf(boundValue(nodeType, true), nodeType);
    auto rels = catalog().relTablesReferencing(nodeTable);
    for (auto rel : rels) {
        auto relEntry = *rel; // the catalog may be copied by nothing here, but insert paths re-read it
        auto time = relTimeOf(relEntry, nodeType);
        std::vector<property_id_t> props;
        for (auto& p : relEntry.properties) {
            props.push_back(p.id);
        }
        std::vector<property_id_t> read{SRC_COLUMN, DST_COLUMN};
        read.insert(read.end(), props.begin(), props.end());
        auto propIndex = [&](property_id_t p) {
            return static_cast<int>(std::find(props.begin(), props.end(), p) - props.begin()) + 2;
        };
        for (auto& conn : relEntry.connections) {
            for (int side = 0; side < 2; side++) {
                if ((side == 0 ? conn.src : conn.dst) != nodeTable) {
                    continue;
                }
                auto touching = relsTouching(relEntry, tableData(conn.id), middle.old, side == 0, segmentSizeLog2());
                if (touching->size() == 0) {
                    continue;
                }
                auto chunk = gather(conn.id, touching->view(), read);
                auto v = chunk.table->view();
                auto ends = toOffsets(v.column(side));
                std::unique_ptr<cudf::column> relFrom, relTo, neverValid;
                if (time.valid) {
                    relFrom = cudf::replace_nulls(v.column(propIndex(time.from)), *lo, gpu::stream(), mr());
                    relTo = cudf::replace_nulls(v.column(propIndex(time.to)), *hi, gpu::stream(), mr());
                    // A rel with a NULL start is never valid (V20): no part of it moves anywhere.
                    neverValid = cudf::unary_operation(cudf::is_valid(v.column(propIndex(time.from)), gpu::stream(), mr())->view(),
                        cudf::unary_operator::NOT, gpu::stream(), mr());
                }
                // Per rel: whether its end row got a left / right piece (W11: a row whose portion
                // covers it is not split, and its rels keep their bounds).
                std::unique_ptr<cudf::column> hitLeft, hitRight;
                // Per end row: position in a part (old is sorted), or none.
                auto lookup = [&](const SplitPiece& part, std::unique_ptr<cudf::column>& position) {
                    auto m = part.old.size();
                    if (m == 0) {
                        return boolColumn(false, ends->size());
                    }
                    auto lb = cudf::lower_bound(cudf::table_view({part.old}), cudf::table_view({ends->view()}),
                        {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream(), mr());
                    cudf::numeric_scalar<cudf::size_type> a(0, true, gpu::stream(), mr());
                    cudf::numeric_scalar<cudf::size_type> b(m - 1, true, gpu::stream(), mr());
                    position = cudf::clamp(lb->view(), a, b, gpu::stream(), mr());
                    auto got = cudf::gather(cudf::table_view({part.old}), position->view(),
                        cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
                    return compareColumns(got->view().column(0), ends->view(), cudf::binary_operator::EQUAL);
                };
                for (auto* part : {&left, &right}) {
                    std::unique_ptr<cudf::column> position;
                    auto hit = lookup(*part, position);
                    (part == &left ? hitLeft : hitRight) = std::make_unique<cudf::column>(hit->view(), gpu::stream(), mr());
                    if (!anyTrue(hit->view())) {
                        continue;
                    }
                    auto hitRows = cudf::apply_boolean_mask(v, hit->view(), gpu::stream(), mr());
                    auto hitPos = cudf::apply_boolean_mask(cudf::table_view({position->view()}), hit->view(),
                        gpu::stream(), mr());
                    auto info = cudf::gather(cudf::table_view({part->piece, part->from, part->to}),
                        hitPos->view().column(0), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
                    auto h = hitRows->view();
                    std::unique_ptr<cudf::column> f, e, keep;
                    if (time.valid) {
                        f = cudf::replace_nulls(h.column(propIndex(time.from)), *lo, gpu::stream(), mr());
                        e = cudf::replace_nulls(h.column(propIndex(time.to)), *hi, gpu::stream(), mr());
                        keep = both(overlapsPart(time, f->view(), e->view(), info->view().column(1), info->view().column(2))->view(),
                            cudf::is_valid(h.column(propIndex(time.from)), gpu::stream(), mr())->view());
                    } else if (time.event) {
                        keep = overlapsPart(time, h.column(propIndex(time.from)), h.column(propIndex(time.from)),
                            info->view().column(1), info->view().column(2));
                    } else {
                        keep = boolColumn(true, h.num_rows());
                    }
                    std::unique_ptr<cudf::column> clippedFrom, clippedTo;
                    if (time.valid) {
                        // The split is at the portion's bounds only: the copy on the left piece ends
                        // at FROM and keeps the rel's own start, the one on the right starts at TO
                        // and keeps the rel's own end (a rel may reach past its node on a plain key).
                        clippedFrom = part == &left ? std::make_unique<cudf::column>(f->view(), gpu::stream(), mr())
                                                    : maxOf(f->view(), info->view().column(1));
                        auto m = part == &left ? minOf(e->view(), info->view().column(2))
                                               : std::make_unique<cudf::column>(e->view(), gpu::stream(), mr());
                        clippedTo = unbounded(m->view(), *hi);
                    }
                    std::vector<cudf::column_view> cols;
                    for (int c = 0; c < h.num_columns(); c++) {
                        if (c == side) {
                            cols.push_back(info->view().column(0));
                        } else if (time.valid && c == propIndex(time.from)) {
                            cols.push_back(clippedFrom->view());
                        } else if (time.valid && c == propIndex(time.to)) {
                            cols.push_back(clippedTo->view());
                        } else {
                            cols.push_back(h.column(c));
                        }
                    }
                    auto copies = cudf::apply_boolean_mask(cudf::table_view(cols), keep->view(), gpu::stream(), mr());
                    if (copies->num_rows() == 0) {
                        continue;
                    }
                    std::vector<cudf::column_view> propViews;
                    for (size_t i = 0; i < props.size(); i++) {
                        propViews.push_back(copies->view().column(static_cast<int>(i) + 2));
                    }
                    insertRelsRaw(conn.id, copies->view().column(0), copies->view().column(1), props,
                        cudf::table_view(propViews));
                }
                // The rels staying on the row, which now holds only the middle part.
                if (middleDeleted) {
                    deleteRels(conn.id, touching->view());
                    continue;
                }
                std::unique_ptr<cudf::column> position;
                lookup(middle, position);
                auto info = cudf::gather(cudf::table_view({middle.from, middle.to}), position->view(),
                    cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream(), mr());
                if (!time.valid && !time.event) {
                    continue;
                }
                auto keep = time.valid
                                ? overlapsPart(time, relFrom->view(), relTo->view(), info->view().column(0), info->view().column(1))
                                : overlapsPart(time, v.column(propIndex(time.from)), v.column(propIndex(time.from)),
                                      info->view().column(0), info->view().column(1));
                if (time.valid) { // a never-valid rel stays where it is
                    keep = cudf::binary_operation(keep->view(), neverValid->view(), cudf::binary_operator::LOGICAL_OR,
                        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
                }
                auto gone = cudf::apply_boolean_mask(cudf::table_view({touching->view()}),
                    cudf::unary_operation(keep->view(), cudf::unary_operator::NOT, gpu::stream(), mr())->view(),
                    gpu::stream(), mr());
                if (time.valid) {
                    // Trim to the middle only on the sides a piece took over, and rewrite only the
                    // rels whose bounds change (W11).
                    auto f = cudf::copy_if_else(maxOf(relFrom->view(), info->view().column(0))->view(), relFrom->view(),
                        hitLeft->view(), gpu::stream(), mr());
                    auto m = cudf::copy_if_else(minOf(relTo->view(), info->view().column(1))->view(), relTo->view(),
                        hitRight->view(), gpu::stream(), mr());
                    auto changed = cudf::binary_operation(
                        compareColumns(f->view(), relFrom->view(), cudf::binary_operator::NOT_EQUAL)->view(),
                        compareColumns(m->view(), relTo->view(), cudf::binary_operator::NOT_EQUAL)->view(),
                        cudf::binary_operator::LOGICAL_OR, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream(), mr());
                    auto rewrite = both(both(keep->view(), changed->view())->view(),
                        cudf::unary_operation(neverValid->view(), cudf::unary_operator::NOT, gpu::stream(), mr())->view());
                    auto e = unbounded(m->view(), *hi);
                    auto kept = cudf::apply_boolean_mask(cudf::table_view({touching->view(), f->view(), e->view()}),
                        rewrite->view(), gpu::stream(), mr());
                    if (kept->num_rows() > 0) {
                        updateProperty(conn.id, kept->view().column(0), time.from, kept->view().column(1));
                        updateProperty(conn.id, kept->view().column(0), time.to, kept->view().column(2));
                    }
                }
                if (gone->num_rows() > 0) {
                    deleteRels(conn.id, gone->view().column(0));
                }
            }
        }
    }
}

} // namespace creekdb::storage
