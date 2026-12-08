// IX-10..IX-12: see index_lookup.h.
#include "processor/operator/index_lookup.h"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

IndexLookup::IndexLookup(OperatorPtr child, std::vector<table_id_t> tables, std::vector<property_id_t> columns,
    std::vector<ExprPtr> equal, std::optional<Bound> lower, std::optional<Bound> upper, std::string idName,
    std::string label)
    : PhysicalOperator(children(std::move(child))), tables_(std::move(tables)), columns_(std::move(columns)),
      equal_(std::move(equal)), lower_(std::move(lower)), upper_(std::move(upper)), label_(std::move(label)) {
    schema_ = this->child().schema();
    schema_.add(std::move(idName), TypeID::INTERNAL_ID);
}

std::string IndexLookup::details() const {
    std::string s = label_;
    for (const auto& e : equal_) {
        s += " = " + e->toString();
    }
    if (lower_) {
        s += std::string(lower_->inclusive ? " >= " : " > ") + lower_->value->toString();
    }
    if (upper_) {
        s += std::string(upper_->inclusive ? " <= " : " < ") + upper_->value->toString();
    }
    return s;
}

std::optional<Chunk> IndexLookup::nextImpl(ExecContext& ctx) {
    auto chunk = child().next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    if (!ctx.reader) {
        throw InternalException("an index lookup has no storage transaction");
    }
    std::vector<std::unique_ptr<cudf::column>> values;
    std::vector<cudf::column_view> equal;
    for (const auto& e : equal_) {
        values.push_back(e->evaluate(*chunk, ctx));
        equal.push_back(values.back()->view());
    }
    std::unique_ptr<cudf::column> lower, upper;
    GraphReader::IndexRange range;
    range.equal = cudf::table_view(equal);
    range.numProbes = chunk->numRows();
    if (lower_) {
        lower = lower_->value->evaluate(*chunk, ctx);
        range.lowerInclusive = lower_->inclusive;
    }
    cudf::column_view lowerView, upperView;
    if (lower) {
        lowerView = lower->view();
        range.lower = &lowerView;
    }
    if (upper_) {
        upper = upper_->value->evaluate(*chunk, ctx);
        upperView = upper->view();
        range.upper = &upperView;
        range.upperInclusive = upper_->inclusive;
    }
    const auto input = chunk->table->view();
    std::vector<std::unique_ptr<cudf::table>> parts;
    for (auto table : tables_) {
        auto found = ctx.reader->lookupIndex(table, columns_, range);
        auto rows = cudf::gather(input, found->view().column(0), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
        auto ids = gpu::int64WithConstant(found->view().column(1), static_cast<int64_t>(table) << 48,
            cudf::binary_operator::BITWISE_OR);
        auto columns = rows->release();
        columns.push_back(std::move(ids));
        parts.push_back(std::make_unique<cudf::table>(std::move(columns)));
    }
    if (parts.size() == 1) {
        return output(std::move(parts[0]));
    }
    std::vector<cudf::table_view> views;
    for (const auto& p : parts) {
        views.push_back(p->view());
    }
    return output(cudf::concatenate(views, gpu::stream()));
}

} // namespace creekdb::processor
