#include "temporal/system_time.h"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>

#include "common/gpu.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "storage/transaction.h"

namespace creekdb::temporal {

SystemVersionScan::SystemVersionScan(std::vector<catalog::table_id_t> tables, std::string idName,
    std::vector<processor::ScanColumn> columns, int64_t from, std::optional<int64_t> to, std::string label)
    : PhysicalOperator([&] {
          processor::Schema s;
          s.add(idName, TypeID::INTERNAL_ID);
          for (const auto& c : columns) {
              s.add(c.name, c.type);
          }
          return s;
      }(),
          {}),
      tables_(std::move(tables)), columns_(std::move(columns)), from_(from), to_(to), label_(std::move(label)) {}

std::string SystemVersionScan::details() const {
    return label_ + " tx [" + std::to_string(from_) + ", " + (to_ ? std::to_string(*to_) : std::string("inf")) + ")";
}

std::optional<Chunk> SystemVersionScan::nextImpl(processor::ExecContext& ctx) {
    if (!ctx.reader) {
        throw InternalException("SystemVersionScan without a transaction");
    }
    const auto& reader = *ctx.reader;
    while (next_ < tables_.size()) {
        const size_t index = next_++;
        const auto table = tables_[index];
        const auto* owner = reader.catalog().findRelTableOfConnection(table);
        if (!owner) {
            owner = &reader.catalog().getTable(table);
        }
        const bool versioned = owner->temporal.systemVersioning;
        // Columns storage reads; the hidden TX columns come at the end of its result.
        std::vector<catalog::property_id_t> props;
        std::vector<int> where(columns_.size(), -1);
        for (size_t c = 0; c < columns_.size(); ++c) {
            const auto p = columns_[c].perTable[index];
            if (p == catalog::INVALID_PROPERTY_ID || p == storage::TX_FROM_COLUMN || p == storage::TX_TO_COLUMN) {
                continue;
            }
            where[c] = static_cast<int>(props.size());
            props.push_back(p);
        }
        std::unique_ptr<cudf::table> rows;
        int idColumn = 0, txFrom = -1, txTo = -1;
        if (versioned) {
            auto chunk = reader.versionsBetween(table, props, from_, to_);
            if (chunk.numRows() == 0) {
                continue;
            }
            idColumn = static_cast<int>(props.size());
            txFrom = idColumn + 1;
            txTo = idColumn + 2;
            rows = std::move(chunk.table);
        } else {
            std::vector<catalog::property_id_t> read = props;
            idColumn = static_cast<int>(read.size());
            read.push_back(processor::ID_COLUMN);
            std::vector<std::unique_ptr<cudf::table>> parts;
            std::vector<cudf::table_view> views;
            for (uint32_t s = 0; s < reader.numSegments(table); ++s) {
                auto c = reader.readSegment(table, s, read);
                if (c.numRows() > 0) {
                    parts.push_back(std::move(c.table));
                    views.push_back(parts.back()->view());
                }
            }
            if (views.empty()) {
                continue;
            }
            rows = views.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream());
        }
        const auto n = rows->num_rows();
        auto cols = rows->release();
        std::vector<std::unique_ptr<cudf::column>> out;
        if (versioned) { // ENTITY is the offset
            cudf::numeric_scalar<int64_t> tag(static_cast<int64_t>(table) << 48, true, gpu::stream());
            out.push_back(cudf::binary_operation(cols[idColumn]->view(), tag, cudf::binary_operator::BITWISE_OR,
                cudf::data_type{cudf::type_id::INT64}, gpu::stream()));
        } else {
            out.push_back(std::move(cols[idColumn]));
        }
        for (size_t c = 0; c < columns_.size(); ++c) {
            const auto p = columns_[c].perTable[index];
            if (where[c] >= 0) {
                out.push_back(std::move(cols[where[c]]));
            } else if (versioned && p == storage::TX_FROM_COLUMN) {
                out.push_back(std::make_unique<cudf::column>(cols[txFrom]->view(), gpu::stream()));
            } else if (versioned && p == storage::TX_TO_COLUMN) {
                out.push_back(std::make_unique<cudf::column>(cols[txTo]->view(), gpu::stream()));
            } else {
                out.push_back(processor::constantColumn(Value::null(columns_[c].type), n));
            }
        }
        return output(std::make_unique<cudf::table>(std::move(out)));
    }
    return std::nullopt;
}

} // namespace creekdb::temporal
