// IX-10..IX-12, CN-01, CN-02: the transaction's side of sorted property indexes and of the constraints that
// read them (storage/secondary_index.h).
#include <numeric>

#include <cudf/concatenate.hpp>
#include <cudf/stream_compaction.hpp>

#include "common/cudf_types.h"
#include "common/gpu.h"
#include "storage/column_util.h"
#include "storage/secondary_index.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/value_column.h"

namespace creekdb::storage {

namespace {

std::string valuesText(const std::vector<Value>& values) {
    if (values.size() == 1) {
        return values[0].toString();
    }
    std::string out = "(";
    for (size_t i = 0; i < values.size(); i++) {
        out += (i ? ", " : "") + values[i].toString();
    }
    return out + ")";
}

std::string columnsText(const catalog::TableEntry& entry, const std::vector<property_id_t>& columns) {
    std::string out;
    for (size_t i = 0; i < columns.size(); i++) {
        out += (i ? ", " : "") + entry.findProperty(columns[i])->name;
    }
    return entry.name + "(" + out + ")";
}

} // namespace

std::unique_ptr<cudf::table> Transaction::lookupIndex(table_id_t table, const std::vector<property_id_t>& columns,
    const IndexRange& range) const {
    const auto& data = tableData(table);
    auto index = secondaryIndexOf(entryOf(catalog(), table), data, columns, segmentSizeLog2());
    IndexProbe probe;
    probe.equal = range.equal;
    if (range.lower) {
        probe.lower = *range.lower;
    }
    if (range.upper) {
        probe.upper = *range.upper;
    }
    probe.lowerInclusive = range.lowerInclusive;
    probe.upperInclusive = range.upperInclusive;
    probe.numProbes = range.numProbes;
    return probeIndex(*index, probe);
}

void Transaction::buildIndex(table_id_t table, const std::vector<property_id_t>& columns) const {
    (void)secondaryIndexOf(entryOf(catalog(), table), tableData(table), columns, segmentSizeLog2());
}

std::unique_ptr<cudf::column> Transaction::changedRows(table_id_t table, uint64_t sinceVersion,
    const std::vector<property_id_t>& columns) const {
    const auto& data = tableData(table);
    auto changes = rowChangesSince(data, sinceVersion);
    std::vector<std::unique_ptr<cudf::column>> owned;
    std::vector<cudf::column_view> parts;
    if (!changes) {
        for (uint32_t s = 0; s < data.segments.size(); s++) {
            auto ids = readSegment(table, s, {ID_COLUMN});
            owned.push_back(toOffsets(ids.table->view().column(0)));
            parts.push_back(owned.back()->view());
        }
    } else {
        for (const auto& [from, to] : changes->inserted) {
            owned.push_back(sequenceColumn(static_cast<int64_t>(from), rowsInOneColumn(to - from, "inserted rows")));
            parts.push_back(owned.back()->view());
        }
        for (const auto& [property, rows] : changes->updated) {
            if (columns.empty() || std::find(columns.begin(), columns.end(), property) != columns.end()) {
                parts.push_back(rows->view());
            }
        }
    }
    if (parts.empty()) {
        return sequenceColumn(0, 0);
    }
    auto all = parts.size() == 1 ? std::make_unique<cudf::column>(parts[0], gpu::stream(), gpu::memoryResource())
                                 : cudf::concatenate(parts, gpu::stream(), gpu::memoryResource());
    if (!changes) {
        return all; // segment order is offset order; only live rows were read
    }
    auto sorted = dedupLast(all->view()).first;
    if (sorted->size() == 0) {
        return sorted;
    }
    auto live = liveAt(data, sorted->view(), segmentSizeLog2());
    auto kept = cudf::apply_boolean_mask(cudf::table_view({sorted->view()}), live->view(), gpu::stream(),
        gpu::memoryResource());
    return std::move(kept->release()[0]);
}

void Transaction::checkUnique(table_id_t table, const std::vector<property_id_t>& columns, const cudf::column_view& rows,
    const std::string& constraint) const {
    if (rows.size() == 0) {
        return;
    }
    const auto& entry = entryOf(catalog(), table);
    const auto& data = tableData(table);
    const auto log2 = segmentSizeLog2();
    auto index = secondaryIndexOf(entry, data, columns, log2);
    auto keys = gatherRows(entry, data, rows, columns, log2);
    std::vector<cudf::size_type> all(columns.size());
    std::iota(all.begin(), all.end(), 0);
    auto present = cudf::drop_nulls(keys->view(), all, gpu::stream(), gpu::memoryResource());
    auto counts = countKeys(*index, present->view());
    auto bad = firstCountAbove(counts->view(), 1);
    if (bad < 0) {
        return;
    }
    std::vector<Value> values;
    for (size_t i = 0; i < columns.size(); i++) {
        values.push_back(columnValue(present->view().column(static_cast<int>(i)), entry.findProperty(columns[i])->type,
            static_cast<cudf::size_type>(bad)));
    }
    throw RuntimeException("Found duplicated value " + valuesText(values) + " of " + columnsText(entry, columns) +
                           ", which violates the uniqueness constraint " + constraint + ".");
}

void Transaction::checkNotNull(table_id_t table, property_id_t column, const cudf::column_view& rows,
    const std::string& constraint) const {
    if (rows.size() == 0) {
        return;
    }
    const auto& entry = entryOf(catalog(), table);
    auto values = gatherRows(entry, tableData(table), rows, {column}, segmentSizeLog2());
    if (values->view().column(0).null_count() > 0) {
        throw RuntimeException("Found NULL in " + entry.name + "." + entry.findProperty(column)->name +
                               ", which violates the NOT NULL constraint " + constraint + ".");
    }
}

} // namespace creekdb::storage
