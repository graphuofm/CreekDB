#include "processor/operator/filter.h"

#include <cudf/stream_compaction.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

Filter::Filter(OperatorPtr child, ExprPtr predicate)
    : PhysicalOperator(children(std::move(child))), predicate_(std::move(predicate)) {
    schema_ = this->child().schema();
    if (predicate_->type().id() != TypeID::BOOL && predicate_->type().id() != TypeID::ANY) {
        throw InternalException("filter predicate of type " + predicate_->type().toString());
    }
}

OperatorPtr Filter::clonePipeline() const {
    auto copy = std::make_unique<Filter>(child().clonePipeline(), predicate_);
    copy->pushedDown_ = pushedDown_;
    return copy;
}

std::optional<Chunk> Filter::nextImpl(ExecContext& ctx) {
    if (pushedDown_) {
        return child().next(ctx);
    }
    if (const auto* c = predicate_->constant()) {
        // Constant predicate: all rows or none.
        if (c->isNull() || c->type().id() != TypeID::BOOL || !c->get<uint8_t>()) {
            return std::nullopt;
        }
        return child().next(ctx);
    }
    auto chunk = child().next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    auto mask = predicate_->evaluate(*chunk, ctx);
    auto table = cudf::apply_retention_mask(chunk->table->view(), mask->view(), gpu::stream());
    return Chunk{std::move(table), std::move(chunk->names), std::move(chunk->types)};
}

std::optional<FactorizedChunk> Filter::nextFactorizedImpl(ExecContext& ctx) {
    if (pushedDown_) {
        return pullFactorized(0, ctx);
    }
    if (const auto* c = predicate_->constant()) {
        if (c->isNull() || c->type().id() != TypeID::BOOL || !c->get<uint8_t>()) {
            return std::nullopt;
        }
        return pullFactorized(0, ctx);
    }
    auto chunk = pullFactorized(0, ctx);
    if (!chunk) {
        return std::nullopt;
    }
    std::set<std::string> needed;
    const bool known = predicate_->referencedColumns(needed);
    auto input = chunk->materialize(schema_, known ? &needed : nullptr);
    auto mask = predicate_->evaluateView(input.table(), input.rows, schema_, ctx);
    chunk->applyMask(mask->view(), schema_);
    return chunk;
}

} // namespace creekdb::processor
