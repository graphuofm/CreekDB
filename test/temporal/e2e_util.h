#pragma once

// End-to-end helpers: a database with a temporal graph, queried through creekdb::Connection.

#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "creekdb/creekdb.h"
#include "main/database_impl.h"
#include "processor/chunk_util.h"
#include "reference/temporal_graph.h"
#include "storage/transaction.h"

namespace creekdb::temporal::testing {

inline SystemConfig e2eConfig() {
    SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30;
    return c;
}

// Appends rows through the storage write API (rels: FROM key, TO key, properties).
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

class TemporalE2E : public ::testing::Test {
protected:
    void SetUp() override {
        db = std::make_unique<Database>(":memory:", e2eConfig());
        conn = std::make_unique<Connection>(db.get());
    }

    // Rows of a successful query, "a|b|c" per row, in result order.
    std::vector<std::string> rows(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_TRUE(r->isSuccess()) << text << "\n" << r->getErrorMessage();
        std::vector<std::string> out;
        if (!r->isSuccess()) {
            return out;
        }
        for (uint64_t i = 0; i < r->getNumRows(); i++) {
            std::string s;
            for (uint64_t c = 0; c < r->getNumColumns(); c++) {
                s += (c ? "|" : "") + r->getValue(i, c).toString();
            }
            out.push_back(s);
        }
        return out;
    }
    std::string error(const std::string& text) {
        auto r = conn->query(text);
        EXPECT_FALSE(r->isSuccess()) << text;
        return r->getErrorMessage();
    }
    void run(const std::string& text) { rows(text); }
    // How the engine prints PERIOD(a, b); b = INT64_MAX: unbounded.
    std::string periodText(int64_t a, int64_t b) {
        return rows("RETURN PERIOD(" + std::to_string(a) + ", " +
                    (b == INT64_MAX ? std::string("NULL") : std::to_string(b)) + ")")[0];
    }

    // A reference graph as Account(id = vertex) and Transfer(ts, amount = eid) with the given time
    // type ("INT64", "TIMESTAMP", "DATE"); `eventTime` declares EVENT TIME (ts).
    void loadGraph(const reference::TemporalGraph& g, const std::string& timeType = "INT64",
        bool eventTime = false, const std::string& node = "Account", const std::string& rel = "Transfer") {
        run("CREATE NODE TABLE " + node + "(id INT64, name STRING, PRIMARY KEY(id))");
        run("CREATE REL TABLE " + rel + "(FROM " + node + " TO " + node + ", ts " + timeType +
            ", amount DOUBLE" + (eventTime ? ", EVENT TIME (ts)" : "") + ")");
        std::vector<std::vector<Value>> nodes;
        for (int32_t v = 0; v < g.numVertices; ++v) {
            nodes.push_back({Value(int64_t{v}), Value("n" + std::to_string(v))});
        }
        loadRows(*db, node, {LogicalType(TypeID::INT64), LogicalType(TypeID::STRING)}, nodes);
        std::vector<std::vector<Value>> rels;
        const LogicalType tt = timeType == "TIMESTAMP" ? LogicalType(TypeID::TIMESTAMP) :
                               timeType == "DATE"      ? LogicalType(TypeID::DATE) :
                                                         LogicalType(TypeID::INT64);
        for (const auto& e : g.edges) {
            Value t = tt.id() == TypeID::DATE ? Value::fixed(tt, static_cast<int32_t>(e.t)) :
                                                Value::fixed(tt, e.t);
            rels.push_back({Value(int64_t{e.src}), Value(int64_t{e.dst}), t,
                Value(static_cast<double>(e.eid))});
        }
        if (!rels.empty()) {
            loadRows(*db, rel, {LogicalType(TypeID::INT64), LogicalType(TypeID::INT64), tt,
                LogicalType(TypeID::DOUBLE)}, rels);
        }
    }

    std::unique_ptr<Database> db;
    std::unique_ptr<Connection> conn;
};

} // namespace creekdb::temporal::testing
