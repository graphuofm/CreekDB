#include "processor/operator/shared.h"

#include <algorithm>

#include <cudf/copying.hpp>

#include "common/gpu.h"

namespace creekdb::processor {

void SharedTable::materialize(ExecContext& ctx) {
    if (materialized_) {
        return;
    }
    const size_t budget = operatorBudget(ctx);
    size_t onDevice = 0;
    source_->open(ctx);
    while (auto c = source_->next(ctx)) {
        if (c->numRows() == 0) {
            continue;
        }
        const size_t bytes = c->table->alloc_size();
        Piece piece;
        if (onDevice + bytes > budget) {
            piece.host = std::make_shared<HostTable>(c->table->view());
            piece.host->finishTransfer(); // the packed device copy must not pile up
        } else {
            onDevice += bytes;
            piece.device = std::shared_ptr<const cudf::table>(std::move(c->table));
        }
        pieces_.push_back(std::move(piece));
    }
    source_->close();
    materialized_ = true;
}

std::shared_ptr<const cudf::table> SharedTable::piece(size_t i) const {
    const auto& p = pieces_.at(i);
    return p.device ? p.device : std::shared_ptr<const cudf::table>(p.host->toDevice());
}

void SharedTable::reset() {
    pieces_.clear();
    materialized_ = false;
    closed_ = 0;
}

SharedScan::SharedScan(std::shared_ptr<SharedTable> table)
    : PhysicalOperator(table->schema(), {}), table_(std::move(table)) {
    table_->scans_.push_back(this);
}

SharedScan::~SharedScan() {
    auto& scans = table_->scans_;
    scans.erase(std::find(scans.begin(), scans.end(), this));
}

std::string SharedScan::details() const {
    return std::to_string(schema_.size()) + " columns";
}

void SharedScan::openImpl(ExecContext& ctx) {
    nextPiece_ = 0;
    current_.reset();
    position_ = 0;
    opened_ = true;
    table_->materialize(ctx);
}

void SharedScan::closeImpl() {
    current_.reset();
    if (opened_) {
        opened_ = false;
        if (++table_->closed_ >= table_->scans_.size()) {
            table_->reset();
        }
    }
}

std::optional<Chunk> SharedScan::nextImpl(ExecContext& ctx) {
    table_->materialize(ctx);
    while (!current_ || position_ >= current_->num_rows()) {
        if (nextPiece_ >= table_->numPieces()) {
            current_.reset();
            return std::nullopt;
        }
        current_ = table_->piece(nextPiece_++);
        position_ = 0;
    }
    const auto total = current_->num_rows();
    auto end = static_cast<cudf::size_type>(
        std::min<int64_t>(total, static_cast<int64_t>(position_) + std::max<int64_t>(1, ctx.chunkRows)));
    auto view = cudf::slice(current_->view(), {position_, end})[0];
    position_ = end;
    return output(std::make_unique<cudf::table>(view, gpu::stream()));
}

} // namespace creekdb::processor
