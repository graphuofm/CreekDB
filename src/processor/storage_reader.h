#pragma once

#include <map>

#include "processor/graph_reader.h"
#include "storage/table_data.h"
#include "storage/transaction.h"

namespace creekdb::processor {

// GraphReader over a storage transaction.
class StorageReader final : public GraphReader {
public:
    explicit StorageReader(const storage::Transaction& transaction) : txn_(transaction) {}

    const catalog::Catalog& catalog() const override { return txn_.catalog(); }
    uint64_t numRows(table_id_t table) const override { return txn_.numRows(table); }
    uint64_t numOffsets(table_id_t table) const override { return txn_.numOffsets(table); }
    uint32_t numSegments(table_id_t table) const override { return txn_.numSegments(table); }
    Chunk readSegment(table_id_t table, uint32_t segment,
        const std::vector<property_id_t>& columns) const override {
        return txn_.readSegment(table, segment, columns);
    }
    std::optional<SegmentColumns> segmentColumns(table_id_t table, uint32_t segment,
        const std::vector<property_id_t>& columns) const override {
        auto c = txn_.segmentColumns(table, segment, columns);
        return SegmentColumns{std::move(c.views), c.rows, std::move(c.owner)};
    }
    std::optional<int64_t> rebuiltAsOf(table_id_t table) const override { return txn_.rebuiltAsOf(table); }
    Chunk versionsBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from,
        std::optional<int64_t> to) const override {
        return txn_.versionsBetween(table, columns, from, to);
    }
    Chunk changesBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from, int64_t to) const override {
        return txn_.changesBetween(table, columns, from, to);
    }
    Chunk gather(table_id_t table, const cudf::column_view& rows,
        const std::vector<property_id_t>& columns) const override {
        return txn_.gather(table, rows, columns);
    }
    std::unique_ptr<cudf::column> lookupPrimaryKey(table_id_t nodeTable,
        const cudf::column_view& keys) const override {
        return txn_.lookupPrimaryKey(nodeTable, keys);
    }
    std::unique_ptr<cudf::table> lookupPrimaryKeyVersions(table_id_t nodeTable,
        const cudf::column_view& keys) const override {
        return txn_.lookupPrimaryKeyAll(nodeTable, keys);
    }
    std::unique_ptr<cudf::table> lookupIndex(table_id_t table, const std::vector<property_id_t>& columns,
        const IndexRange& range) const override {
        storage::Transaction::IndexRange r;
        r.equal = range.equal;
        r.lower = range.lower;
        r.upper = range.upper;
        r.lowerInclusive = range.lowerInclusive;
        r.upperInclusive = range.upperInclusive;
        r.numProbes = range.numProbes;
        return txn_.lookupIndex(table, columns, r);
    }
    std::shared_ptr<const cudf::column> versionRepresentatives(table_id_t nodeTable) const override {
        return txn_.versionRepresentatives(nodeTable);
    }
    std::shared_ptr<const graph::Topology> topology(table_id_t relConnection) const override {
        return txn_.topology(relConnection);
    }
    std::shared_ptr<const temporal::ShortcutTable> temporalShortcuts(table_id_t relConnection) const override {
        return txn_.temporalShortcuts(relConnection);
    }
    std::shared_ptr<const graph::Topology> snapshotTopology(table_id_t relConnection, const Value& time) const override {
        return txn_.snapshotTopology(relConnection, time);
    }
    std::shared_ptr<const cudf::table> validTimesInCsrOrder(table_id_t relConnection, bool backward) const override {
        return txn_.validTimesInCsrOrder(relConnection, backward);
    }
    std::shared_ptr<const temporal::TemporalGraph> temporalGraph(table_id_t relConnection, property_id_t time,
        property_id_t weight) const override {
        return txn_.temporalGraph(relConnection, time, weight);
    }
    std::shared_ptr<const void> tableVersion(table_id_t table) const override;
    uint64_t tableVersionNumber(table_id_t table) const override { return txn_.tableVersion(table); }
    std::optional<RowChanges> changesSince(table_id_t table, uint64_t version) const override;
    uint64_t distinctCount(table_id_t table, property_id_t property) const override;
    double residentFraction(table_id_t table, property_id_t property) const override {
        return txn_.residentFraction(table, property);
    }
    std::vector<uint32_t> segmentsMatching(table_id_t table, property_id_t property, ZoneOp op,
        const Value& value) const override {
        return txn_.segmentsMatching(table, property, static_cast<storage::CompareOp>(op), value);
    }
    void prefetch(table_id_t table, const std::vector<property_id_t>& columns,
        uint32_t segment) const override {
        txn_.prefetch(table, columns, {segment});
    }
    std::optional<ColumnStatistics> columnStatistics(table_id_t table,
        property_id_t property) const override;

private:
    const storage::Transaction& txn_;
};

} // namespace creekdb::processor
