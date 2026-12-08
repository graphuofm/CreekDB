// ML-02 feature store, engine side: FEATURE_CHUNK(table, properties, start := 0, count := -1)
// reads the property columns of a node table, or of a rel table with one FROM-TO pair, for the row
// offsets [start, start + count): columns `offset` INT64 then one per property with the property's
// type, live rows only, by offset. The Python feature store (creekdb.ml.FeatureStore) turns the
// columns into torch tensors over the same device memory and assembles large tables chunk by chunk.
//
// ML-06 write-back, engine side: writeProperty (ml/features.h) for table functions that write
// their results as properties inside the statement's write transaction.

#include "ml/features.h"

#include <algorithm>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <thrust/for_each.h>

#include "common/cudf_types.h"
#include "creekdb/exception.h"
#include "graph/csr.h"
#include "graph/detail/device_utils.cuh"
#include "ml/args.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"
#include "storage/transaction.h"

namespace creekdb::ml {

using graph::detail::deviceVector;
using graph::detail::policy;
using graph::detail::stream;

std::unique_ptr<cudf::column> liveMask(const processor::GraphReader& r, catalog::table_id_t table) {
    const uint64_t offsets = r.numOffsets(table);
    if (r.numRows(table) == offsets) {
        return nullptr;
    }
    auto live = deviceVector<uint8_t>(offsets);
    GG_CUDA_CHECK(cudaMemsetAsync(live.data(), 0, offsets, stream().get()));
    for (uint32_t s = 0; s < r.numSegments(table); s++) {
        auto chunk = r.readSegment(table, s, {processor::ID_COLUMN});
        auto ids = chunk.table->view().column(0);
        const int64_t* ip = ids.data<int64_t>();
        uint8_t* lp = live.data();
        thrust::for_each(policy(), ip, ip + ids.size(),
            [=] __device__(int64_t id) { lp[graph::internalIdOffset(id)] = 1; });
    }
    const auto n = static_cast<cudf::size_type>(offsets);
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, n, live.release(),
        rmm::device_buffer{}, 0);
}

StorageTable storageTable(const catalog::Catalog& c, const std::string& name, const std::string& function) {
    const auto& t = c.getTable(name);
    StorageTable out;
    out.entry = &t;
    if (t.isNode()) {
        out.id = t.id;
        return out;
    }
    if (t.connections.size() != 1) {
        throw BinderException(function + ": rel table " + t.name + " has " + std::to_string(t.connections.size()) +
                              " FROM-TO pairs; it reads and writes tables of one pair.");
    }
    out.id = t.connections[0].id;
    return out;
}

void writeProperty(processor::ExecContext& ec, catalog::table_id_t table, catalog::property_id_t property,
    const cudf::column_view& offsets, const cudf::column_view& values, int64_t batchRows) {
    if (!ec.transaction) {
        throw RuntimeException("Writing results back needs a write transaction.");
    }
    if (offsets.size() != values.size()) {
        throw InternalException("writeProperty: offsets and values differ in length");
    }
    const int64_t n = offsets.size();
    const int64_t step = batchRows > 0 ? batchRows : std::max<int64_t>(n, 1);
    for (int64_t lo = 0; lo < n; lo += step) {
        const auto hi = static_cast<cudf::size_type>(std::min(n, lo + step));
        const auto from = static_cast<cudf::size_type>(lo);
        auto rows = cudf::slice(offsets, {from, hi}, stream()).front();
        auto vals = cudf::slice(values, {from, hi}, stream()).front();
        ec.transaction->updateProperty(table, rows, property, vals);
        ec.checkInterrupt();
    }
}

namespace {

using processor::BoundTableFunction;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

void registerFeatureChunk() {
    TableFunction f;
    f.name = "FEATURE_CHUNK";
    f.minArgs = 2;
    f.maxArgs = 4;
    f.bind = [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a("FEATURE_CHUNK", values, ctx, 2, {"START", "COUNT"});
        auto table = storageTable(*ctx.catalog, a.string(0, "a table name"), "FEATURE_CHUNK");
        auto names = stringList(a.at(1), "FEATURE_CHUNK properties");
        const int64_t start = a.integer("START", 0);
        const int64_t count = a.integer("COUNT", -1);
        if (start < 0) throw BinderException("FEATURE_CHUNK: start must be >= 0.");
        Schema schema;
        schema.add("offset", TypeID::INT64);
        std::vector<catalog::property_id_t> props;
        for (const auto& n : names) {
            const auto& p = table.entry->getProperty(n);
            if (p.name == "offset") throw BinderException("FEATURE_CHUNK: a property named offset clashes with the offset column.");
            props.push_back(p.id);
            schema.add(p.name, p.type);
        }
        BoundTableFunction b;
        b.name = "FEATURE_CHUNK";
        b.schema = schema;
        b.partialYield = true;
        const auto id = table.id;
        b.produce = [id, props, start, count, schema](processor::ExecContext& ec) {
            const auto& r = *ec.reader;
            const int64_t total = static_cast<int64_t>(r.numOffsets(id));
            const int64_t lo = std::min(start, total);
            const int64_t hi = count < 0 ? total : std::min(total, lo + count);
            const auto n = rowsInOneColumn(static_cast<uint64_t>(hi - lo), "a feature chunk");
            auto rows = processor::sequenceColumn(n, lo);
            auto gathered = props.empty() ? std::make_unique<cudf::table>() : r.gather(id, rows->view(), props).table;
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(std::move(rows));
            for (auto& c : gathered->release()) cols.push_back(std::move(c));
            auto out = std::make_unique<cudf::table>(std::move(cols));
            if (auto live = liveMask(r, id)) {
                auto part = cudf::slice(live->view(), {static_cast<cudf::size_type>(lo), static_cast<cudf::size_type>(hi)},
                    stream()).front();
                out = cudf::apply_boolean_mask(out->view(), part, stream(), gpu::memoryResource());
            }
            return processor::makeChunk(std::move(out), schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

// FEATURE_VERSION(table): one row (version, offsets). `version` names the table's data as this statement
// sees it: a client that keeps tensors of the table (creekdb.ml.FeatureStore) compares it and reads again
// when it differs; 0 means unknown (do not cache). `offsets` is the number of row offsets the table has
// handed out, live or deleted: a tensor row at or past it does not exist.
void registerFeatureVersion() {
    TableFunction f;
    f.name = "FEATURE_VERSION";
    f.minArgs = 1;
    f.maxArgs = 1;
    f.bind = [](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a("FEATURE_VERSION", values, ctx, 1, {});
        const auto id = storageTable(*ctx.catalog, a.string(0, "a table name"), "FEATURE_VERSION").id;
        Schema schema;
        schema.add("version", TypeID::INT64);
        schema.add("offsets", TypeID::INT64);
        BoundTableFunction b;
        b.name = "FEATURE_VERSION";
        b.schema = schema;
        b.partialYield = true;
        b.produce = [id, schema](processor::ExecContext& ec) {
            const auto& r = *ec.reader;
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(processor::sequenceColumn(1, static_cast<int64_t>(r.tableVersionNumber(id))));
            cols.push_back(processor::sequenceColumn(1, static_cast<int64_t>(r.numOffsets(id))));
            return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

[[maybe_unused]] const bool registered = [] {
    registerFeatureChunk();
    registerFeatureVersion();
    return true;
}();

} // namespace

} // namespace creekdb::ml
