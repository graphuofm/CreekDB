// CW-04: the delta merge on the GPU side. CPU commits arrive as host rows; each table gets one upload and
// one GPU operation per kind of change (append, scatter per column, delete), the same table operations WAL
// replay uses, and the change log the secondary indexes catch up from (I2).
#include <cudf/column/column.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "storage/column_util.h"
#include "storage/delta_store.h"
#include "storage/host_pack.h"
#include "storage/storage_manager.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/transaction.h"

namespace creekdb::storage {

std::map<table_id_t, uint64_t> Transaction::applyDelta(const DeltaBatch& batch) {
    std::map<table_id_t, uint64_t> versions;
    for (const auto& b : batch.tables) {
        const auto& entry = entryOf(catalog(), b.table);
        const auto layout = storedColumns(catalog(), b.table);
        if (layout.size() != b.layout.size()) {
            throw InternalException("delta merge: the columns of " + entry.name + " changed under the delta");
        }
        if (!b.inserts.empty()) {
            const auto& data = tableData(b.table);
            if (data.numOffsets != b.firstInsert) {
                throw InternalException("delta merge: rows of " + entry.name + " were appended at offset " +
                                        std::to_string(b.firstInsert) + ", the table has " +
                                        std::to_string(data.numOffsets));
            }
            std::vector<LogicalType> types;
            std::vector<std::vector<Value>> columns(layout.size());
            for (const auto& c : layout) {
                types.push_back(c.type);
            }
            for (const auto& row : b.inserts) {
                for (size_t i = 0; i < layout.size(); i++) {
                    columns[i].push_back((*row)[i]);
                }
            }
            auto packed = packHost(types, columns).toDevice();
            auto next = appendRows(manager_, data, layout, packed.view, &columns, true); // stats folded on the host; KERN-B1 in place
            const auto n = static_cast<cudf::size_type>(b.inserts.size());
            if (entry.isNode()) {
                std::shared_ptr<const PkIndex> index;
                {
                    std::lock_guard lock(data.cacheMutex);
                    index = data.pkIndex;
                }
                if (index) {
                    auto offsets = sequenceColumn(static_cast<int64_t>(b.firstInsert), n);
                    next->pkIndex =
                        extendIndex(*index, packed.view.column(entry.propertyIndex(entry.primaryKey)), offsets->view());
                }
            }
            TableChange change;
            change.insertedFrom = b.firstInsert;
            change.insertedTo = b.firstInsert + b.inserts.size();
            recordChange(*next, data, std::move(change));
            next->planVersion = data.planVersion; // CW6: plans do not depend on these rows
            setTable(b.table, next);
        }
        for (const auto& [column, update] : b.updates) {
            const auto& data = tableData(b.table);
            const auto type = columnType(entry, column);
            std::vector<Value> offsets;
            for (auto o : update.first) {
                offsets.emplace_back(static_cast<int64_t>(o));
            }
            auto packed = packHost({LogicalType(TypeID::INT64), type}, {offsets, update.second}).toDevice();
            auto next = scatterColumn(manager_, data, StoredColumn{column, type}, packed.view.column(0),
                packed.view.column(1), &update.second, true);
            {
                // The key index and the topology do not depend on a property (the key is never updated).
                // The planner estimates came along in scatterColumn.
                std::lock_guard lock(data.cacheMutex);
                next->pkIndex = data.pkIndex;
                next->persistedPk = data.persistedPk;
                next->topologies = data.topologies;
                next->incidence = data.incidence; // KERN-B2: same offsets, same liveness
                next->incidenceCovered = data.incidenceCovered;
            }
            TableChange change;
            change.updatedProperty = column;
            change.updated = std::make_shared<const cudf::column>(packed.view.column(0), gpu::stream());
            recordChange(*next, data, std::move(change));
            next->planVersion = data.planVersion;
            setTable(b.table, next);
        }
        if (!b.deletes.empty()) {
            const auto& data = tableData(b.table);
            std::vector<Value> offsets;
            for (auto o : b.deletes) {
                offsets.emplace_back(static_cast<int64_t>(o));
            }
            auto packed = packHost({LogicalType(TypeID::INT64)}, {offsets}).toDevice();
            auto next = markDeleted(manager_, data, packed.view.column(0));
            std::shared_ptr<const PkIndex> index;
            {
                std::lock_guard lock(data.cacheMutex);
                index = data.pkIndex;
            }
            if (index) {
                next->pkIndex = removeFromIndex(*index, packed.view.column(0));
            }
            TableChange change;
            change.deleted = std::make_shared<const cudf::column>(packed.view.column(0), gpu::stream());
            recordChange(*next, data, std::move(change));
            next->planVersion = data.planVersion;
            setTable(b.table, next);
        }
        versions[b.table] = tableData(b.table).version;
    }
    return versions;
}

} // namespace creekdb::storage
