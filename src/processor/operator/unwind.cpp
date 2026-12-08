#include "processor/operator/unwind.h"

#include <algorithm>
#include <new>
#include <set>

#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/lists/explode.hpp>
#include <cudf/scalar/scalar.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

static Schema unwindSchema(const Schema& in, const ExprPtr& list, std::string outName) {
    auto id = list->type().id();
    if (id != TypeID::LIST && id != TypeID::ARRAY) {
        throw InternalException("UNWIND of " + list->type().toString());
    }
    Schema s = in;
    s.add(std::move(outName), list->type().childType());
    return s;
}

Unwind::Unwind(OperatorPtr child, ExprPtr list, std::string outName)
    : PhysicalOperator(children(std::move(child))), list_(std::move(list)) {
    schema_ = unwindSchema(this->child().schema(), list_, std::move(outName));
}

std::string Unwind::details() const {
    return list_->toString() + " AS " + schema_.names.back();
}

void Unwind::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    input_.reset();
    exploded_.reset();
}

void Unwind::closeImpl() {
    input_.reset(); // a Limit above may have stopped early; a plan kept for later (OPS-05) holds nothing
    exploded_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<FactorizedChunk> Unwind::nextFactorizedImpl(ExecContext& ctx) {
    while (true) {
        if (exploded_) {
            const auto total = exploded_->num_rows();
            const auto end = static_cast<cudf::size_type>(
                std::min<int64_t>(total, static_cast<int64_t>(explodedPosition_) + std::max<int64_t>(1, ctx.chunkRows)));
            auto part = std::make_unique<cudf::table>(
                cudf::slice(exploded_->view(), {explodedPosition_, end})[0], gpu::stream())->release();
            explodedPosition_ = end;
            if (end >= total) {
                exploded_.reset();
            }
            auto level = std::make_shared<FactorLevel>();
            level->rows = part[0]->size();
            level->parent = std::shared_ptr<cudf::column>(std::move(part[0]));
            level->columns.push_back({schema_.names.back(), schema_.types.back(), std::shared_ptr<cudf::column>(std::move(part[1]))});
            FactorizedChunk out = *input_;
            out.addLevel(std::move(level));
            return out;
        }
        if (!input_) {
            input_ = pullFactorized(0, ctx);
            if (!input_) {
                return std::nullopt;
            }
            input_->last().ensureFilled();
            position_ = 0;
            // Lists may be long: start with few rows and learn their length.
            sliceRows_ = static_cast<cudf::size_type>(std::min<int64_t>(input_->rows(), std::max<int64_t>(1, ctx.chunkRows / 16)));
        }
        const auto rows = input_->rows();
        if (position_ >= rows) {
            input_.reset();
            continue;
        }
        const auto end = static_cast<cudf::size_type>(std::min<int64_t>(rows, static_cast<int64_t>(position_) + sliceRows_));
        const auto& inSchema = child().schema();
        std::set<std::string> needed;
        const bool known = list_->referencedColumns(needed);
        try {
            auto columns = input_->materialize(inSchema, known ? &needed : nullptr, -1, std::make_pair(position_, end));
            auto list = list_->evaluateView(columns.table(), columns.rows, inSchema, ctx);
            // (input row, element): rows without elements disappear (NULL and empty lists).
            cudf::numeric_scalar<int32_t> first(position_, true, gpu::stream());
            auto rowNumbers = cudf::sequence(columns.rows, first, gpu::stream());
            exploded_ = cudf::explode(cudf::table_view({rowNumbers->view(), list->view()}), 1, gpu::stream());
        } catch (const std::bad_alloc&) {
            gpu::stream().sync();
            if (end - position_ <= 1) {
                throw;
            }
            sliceRows_ = (end - position_) / 2;
            continue;
        }
        explodedPosition_ = 0;
        const int64_t elements = exploded_->num_rows();
        if (elements == 0) {
            exploded_.reset();
        }
        // Next time about one piece's worth of lists.
        const auto perRow = std::max<int64_t>(1, elements / (end - position_));
        sliceRows_ = static_cast<cudf::size_type>(std::clamp<int64_t>(ctx.chunkRows / perRow, 1, rows));
        position_ = end;
    }
}

std::optional<Chunk> Unwind::nextImpl(ExecContext& ctx) {
    auto chunk = nextFactorizedImpl(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    return chunk->flatten(schema_);
}

} // namespace creekdb::processor
