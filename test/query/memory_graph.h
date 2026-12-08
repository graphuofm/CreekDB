#pragma once

// An in-memory GraphReader for tests: tables are device cuDF tables cut into small segments, rel
// adjacency is built with graph::buildTopology. Stands in for storage::Transaction.

#include <map>

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/join/join.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>

#include "graph/csr.h"
#include "processor/graph_reader.h"
#include "processor/operator/extend.h"
#include "processor/operator/scan.h"
#include "test_util.h"

namespace creekdb::qtest {

class MemoryGraph final : public processor::GraphReader {
public:
    struct Table {
        std::vector<property_id_t> properties;
        std::vector<LogicalType> types;
        std::shared_ptr<cudf::table> data; // one column per property
        std::shared_ptr<cudf::column> src, dst; // rels: INTERNAL_IDs
        std::shared_ptr<const graph::Topology> topology;
        int64_t rows = 0;
    };

    catalog::Catalog cat;
    std::map<table_id_t, Table> tables;
    int64_t segmentRows = 3;

    // columns: (name, type, values); the first column is the primary key.
    table_id_t addNodeTable(const std::string& name, const std::vector<Col>& columns) {
        catalog::NodeTableDefinition def;
        def.name = name;
        for (const auto& c : columns) {
            def.properties.emplace_back(c.name, c.type);
        }
        def.primaryKey = columns.at(0).name;
        auto id = cat.createNodeTable(def);
        store(id, columns);
        return id;
    }

    // src / dst: offsets in the FROM / TO tables.
    table_id_t addRelTable(const std::string& name, const std::string& from, const std::string& to,
        std::vector<int64_t> src, std::vector<int64_t> dst, const std::vector<Col>& columns = {}) {
        catalog::RelTableDefinition def;
        def.name = name;
        def.fromTo.emplace_back(from, to);
        for (const auto& c : columns) {
            def.properties.emplace_back(c.name, c.type);
        }
        auto id = cat.createRelTable(def);
        auto& t = store(id, columns);
        auto fromId = cat.getTable(from).id, toId = cat.getTable(to).id;
        std::vector<Value> s, d;
        for (size_t i = 0; i < src.size(); i++) {
            s.push_back(Value::fixed(LogicalType{TypeID::INTERNAL_ID}, processor::internalID(fromId, src[i])));
            d.push_back(Value::fixed(LogicalType{TypeID::INTERNAL_ID}, processor::internalID(toId, dst[i])));
        }
        t.rows = static_cast<int64_t>(src.size());
        t.src = makeColumn(s, TypeID::INTERNAL_ID);
        t.dst = makeColumn(d, TypeID::INTERNAL_ID);
        t.topology = std::make_shared<graph::Topology>(graph::buildTopology(t.src->view(), t.dst->view(),
            std::nullopt, tables.at(fromId).rows, tables.at(toId).rows));
        return id;
    }

    const catalog::Catalog& catalog() const override { return cat; }
    uint64_t numRows(table_id_t table) const override { return tables.at(table).rows; }
    uint32_t numSegments(table_id_t table) const override {
        return static_cast<uint32_t>((tables.at(table).rows + segmentRows - 1) / segmentRows);
    }

    Chunk readSegment(table_id_t table, uint32_t segment,
        const std::vector<property_id_t>& columns) const override {
        const auto& t = tables.at(table);
        auto begin = static_cast<cudf::size_type>(segment * segmentRows);
        auto end = static_cast<cudf::size_type>(std::min<int64_t>(t.rows, begin + segmentRows));
        std::vector<Value> rows;
        for (auto o = begin; o < end; o++) {
            rows.emplace_back(int64_t{o});
        }
        auto offsets = makeColumn(rows, TypeID::INT64);
        return gatherOffsets(table, offsets->view(), columns);
    }

    Chunk gather(table_id_t table, const cudf::column_view& rows,
        const std::vector<property_id_t>& columns) const override {
        // Offsets of INTERNAL_IDs; NULL positions become -1 (gathered as NULL).
        cudf::numeric_scalar<int64_t> mask(processor::INTERNAL_ID_OFFSET_MASK, true, gpu::stream());
        auto offsets = cudf::binary_operation(rows, mask, cudf::binary_operator::BITWISE_AND,
            cudf::data_type{cudf::type_id::INT64}, gpu::stream());
        cudf::numeric_scalar<int64_t> minusOne(-1, true, gpu::stream());
        auto filled = cudf::replace_nulls(offsets->view(), minusOne, gpu::stream());
        return gatherOffsets(table, filled->view(), columns);
    }

    std::unique_ptr<cudf::column> lookupPrimaryKey(table_id_t table,
        const cudf::column_view& keys) const override {
        // Column 0 is the primary key.
        const auto& t = tables.at(table);
        auto [l, r] = cudf::left_join(cudf::table_view({keys}), cudf::table_view({t.data->view().column(0)}),
            cudf::null_equality::UNEQUAL, gpu::stream());
        auto lc = std::make_unique<cudf::column>(std::move(*l), rmm::device_buffer{}, 0);
        auto rc = std::make_unique<cudf::column>(std::move(*r), rmm::device_buffer{}, 0);
        auto offsets = processor::sequenceColumn(static_cast<cudf::size_type>(t.rows));
        auto matched = cudf::gather(cudf::table_view({offsets->view()}), rc->view(),
            cudf::out_of_bounds_policy::NULLIFY, cudf::negative_index_policy::NOT_ALLOWED, gpu::stream());
        auto placed = cudf::scatter(matched->view(), lc->view(), matched->view(), gpu::stream());
        return std::move(placed->release()[0]);
    }

    std::shared_ptr<const graph::Topology> topology(table_id_t relConnection) const override {
        return tables.at(relConnection).topology;
    }

private:
    Table& store(table_id_t id, const std::vector<Col>& columns) {
        Table t;
        const auto& entry = cat.getTable(id);
        std::vector<std::unique_ptr<cudf::column>> cols;
        for (const auto& c : columns) {
            t.properties.push_back(entry.getProperty(c.name).id);
            t.types.push_back(c.type);
            cols.push_back(makeColumn(c.values, c.type));
            t.rows = static_cast<int64_t>(c.values.size());
        }
        t.data = std::make_shared<cudf::table>(std::move(cols));
        return tables[id] = std::move(t);
    }

    Chunk gatherOffsets(table_id_t table, const cudf::column_view& offsets,
        const std::vector<property_id_t>& columns) const {
        const auto& t = tables.at(table);
        Chunk out;
        std::vector<std::unique_ptr<cudf::column>> cols;
        auto pick = [&](const cudf::column_view& source) {
            auto g = cudf::gather(cudf::table_view({source}), offsets, cudf::out_of_bounds_policy::NULLIFY,
                cudf::negative_index_policy::NOT_ALLOWED, gpu::stream());
            return std::move(g->release()[0]);
        };
        for (auto p : columns) {
            if (p == processor::ID_COLUMN) {
                cudf::numeric_scalar<int64_t> tag(int64_t{table} << 48, true, gpu::stream());
                auto ids = cudf::binary_operation(offsets, tag, cudf::binary_operator::BITWISE_OR,
                    cudf::data_type{cudf::type_id::INT64}, gpu::stream());
                // Keep NULL positions NULL.
                cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream());
                auto valid = cudf::binary_operation(offsets, zero, cudf::binary_operator::GREATER_EQUAL,
                    cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
                cudf::numeric_scalar<int64_t> null(0, false, gpu::stream());
                cols.push_back(cudf::copy_if_else(ids->view(), null, valid->view(), gpu::stream()));
                out.names.push_back("_ID");
                out.types.push_back(TypeID::INTERNAL_ID);
            } else if (p == processor::SRC_COLUMN || p == processor::DST_COLUMN) {
                cols.push_back(pick(p == processor::SRC_COLUMN ? t.src->view() : t.dst->view()));
                out.names.push_back(p == processor::SRC_COLUMN ? "_SRC" : "_DST");
                out.types.push_back(TypeID::INTERNAL_ID);
            } else {
                size_t i = 0;
                while (t.properties.at(i) != p) {
                    i++;
                }
                cols.push_back(pick(t.data->view().column(static_cast<cudf::size_type>(i))));
                out.names.push_back(cat.getTable(table).findProperty(p)->name);
                out.types.push_back(t.types[i]);
            }
        }
        out.table = std::make_unique<cudf::table>(std::move(cols));
        return out;
    }
};

} // namespace creekdb::qtest
