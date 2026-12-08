#include "processor/storage_reader.h"

#include "storage/table_data.h"

namespace creekdb::processor {

std::shared_ptr<const void> StorageReader::tableVersion(table_id_t table) const {
    const auto& tables = txn_.state().tables;
    auto it = tables.find(table);
    return it == tables.end() ? nullptr : std::shared_ptr<const void>(it->second);
}

std::optional<GraphReader::RowChanges> StorageReader::changesSince(table_id_t table, uint64_t version) const {
    auto changes = txn_.changesSince(table, version);
    if (!changes) {
        return std::nullopt;
    }
    RowChanges out;
    out.inserted = std::move(changes->inserted);
    out.deleted = std::move(changes->deleted);
    out.updated = std::move(changes->updated);
    return out;
}

static_assert(ID_COLUMN == storage::ID_COLUMN && SRC_COLUMN == storage::SRC_COLUMN &&
              DST_COLUMN == storage::DST_COLUMN);
static_assert(static_cast<int>(GraphReader::ZoneOp::IS_NOT_NULL) ==
              static_cast<int>(storage::CompareOp::IS_NOT_NULL));

// storage hook (ST-15): HyperLogLog distinct counts over the live rows, not the per-segment max.
uint64_t StorageReader::distinctCount(table_id_t table, property_id_t property) const {
    // Planning must not load cold columns (PL-62): the HyperLogLog pass reads every live row; the
    // per-segment statistics are known without reading them.
    if (txn_.residentFraction(table, property) < 1) {
        if (auto s = txn_.estimatedColumnStats(table, property)) {
            return s->distinctCount;
        }
    }
    return txn_.distinctCount(table, property);
}

// KERN-O11 / GPU-A4: the asked column only, kept across small writes (Transaction::estimatedColumnStats).
std::optional<GraphReader::ColumnStatistics> StorageReader::columnStatistics(table_id_t table,
    property_id_t property) const {
    if (auto s = txn_.estimatedColumnStats(table, property)) {
        return ColumnStatistics{s->min, s->max, s->nullCount};
    }
    return std::nullopt;
}

} // namespace creekdb::processor
