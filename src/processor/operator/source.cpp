#include "processor/operator/source.h"

#include <algorithm>

#include <cudf/copying.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

TableSource::TableSource(std::shared_ptr<const cudf::table> table, Schema schema, std::string label)
    : PhysicalOperator(std::move(schema), {}), table_(std::move(table)), label_(std::move(label)) {}

std::unique_ptr<TableSource> TableSource::fromChunk(Chunk chunk, std::string label) {
    Schema schema{chunk.names, chunk.types};
    return std::make_unique<TableSource>(std::shared_ptr<const cudf::table>(std::move(chunk.table)),
        std::move(schema), std::move(label));
}

std::string TableSource::details() const {
    if (!table_) {
        return label_; // the parameter table of a run that ended
    }
    return (label_.empty() ? "" : label_ + ", ") + std::to_string(table_->num_rows()) + " rows";
}

void TableSource::closeImpl() {
    if (parameters_) {
        table_.reset(); // the batch's: a cached plan does not keep it
    }
    PhysicalOperator::closeImpl();
}

std::unique_ptr<TableSource> TableSource::parameters(std::shared_ptr<const cudf::table> table, Schema schema) {
    auto source = std::make_unique<TableSource>(std::move(table), std::move(schema), "parameters");
    source->parameters_ = true;
    return source;
}

void TableSource::openImpl(ExecContext& ctx) {
    position_ = 0;
    if (parameters_) {
        if (!ctx.parameterTable || ctx.parameterTable->num_columns() != static_cast<cudf::size_type>(schema_.size())) {
            throw InternalException("a batched plan runs without its parameter table");
        }
        table_ = ctx.parameterTable;
    }
}

std::optional<Chunk> TableSource::nextImpl(ExecContext& ctx) {
    if (!table_) {
        throw InternalException("a parameter table read after its run ended");
    }
    auto total = table_->num_rows();
    if (position_ >= total) {
        return std::nullopt;
    }
    auto end = static_cast<cudf::size_type>(
        std::min<int64_t>(total, position_ + std::max<int64_t>(1, ctx.chunkRows)));
    auto view = cudf::slice(table_->view(), {position_, end})[0];
    position_ = end;
    return output(std::make_unique<cudf::table>(view, gpu::stream()));
}

static Schema singleRowSchema() {
    Schema s;
    s.add("#one", TypeID::INT8);
    return s;
}

SingleRowSource::SingleRowSource() : PhysicalOperator(singleRowSchema(), {}) {}

std::optional<Chunk> SingleRowSource::nextImpl(ExecContext&) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn({Value::fixed(LogicalType{TypeID::INT8}, int8_t{0})}, TypeID::INT8));
    return output(std::make_unique<cudf::table>(std::move(cols)));
}

} // namespace creekdb::processor
