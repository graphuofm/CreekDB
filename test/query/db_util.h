#pragma once

// Helpers for end-to-end tests through creekdb::Connection.

#include <cstdlib>
#include <string>
#include <vector>

#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "processor/chunk_util.h"
#include "storage/transaction.h"

namespace creekdb::qtest {

inline SystemConfig testConfig() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    if (const char* bytes = std::getenv("CREEKDB_TEST_GPU_MEMORY")) {
        c.gpuMemoryLimit = std::stoull(bytes);
    }
    return c;
}

// Appends rows to a table in the layout of COPY FROM (rels: FROM key, TO key, properties) through
// the storage write API.
inline void loadRows(Database& db, const std::string& table, const std::vector<LogicalType>& types,
    const std::vector<std::vector<Value>>& rows) {
    auto& storage = db.impl().storage();
    auto txn = storage.beginWrite();
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (size_t c = 0; c < types.size(); c++) {
        std::vector<Value> values;
        for (const auto& r : rows) {
            values.push_back(r[c]);
        }
        columns.push_back(processor::makeColumn(values, types[c]));
    }
    const auto& entry = txn->catalog().getTable(table);
    std::vector<catalog::property_id_t> props;
    for (const auto& p : entry.properties) {
        props.push_back(p.id);
    }
    if (entry.isNode()) {
        std::vector<cudf::column_view> views;
        for (auto& c : columns) {
            views.push_back(c->view());
        }
        txn->insertNodes(entry.id, props, cudf::table_view(views));
    } else {
        const auto& conn = entry.connections.at(0);
        auto src = txn->lookupPrimaryKey(conn.src, columns[0]->view());
        auto dst = txn->lookupPrimaryKey(conn.dst, columns[1]->view());
        std::vector<cudf::column_view> views;
        for (size_t c = 2; c < columns.size(); c++) {
            views.push_back(columns[c]->view());
        }
        txn->insertRels(conn.id, src->view(), dst->view(), props, cudf::table_view(views));
    }
    storage.commit(*txn);
}

// Rows of a result as "a|b|c" strings.
inline std::vector<std::string> resultRows(const QueryResult& r) {
    std::vector<std::string> rows;
    for (uint64_t i = 0; i < r.getNumRows(); i++) {
        std::string s;
        for (uint64_t c = 0; c < r.getNumColumns(); c++) {
            s += (c ? "|" : "") + r.getValue(i, c).toString();
        }
        rows.push_back(s);
    }
    return rows;
}

} // namespace creekdb::qtest
