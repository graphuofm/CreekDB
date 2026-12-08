#include "processor/operator/subquery.h"

#include <cudf/aggregation.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/scalar/scalar.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

namespace {
[[noreturn]] void tooManyRows() {
    throw RuntimeException("A VALUE subquery returned more than one row.");
}
} // namespace

SingleRowCheck::SingleRowCheck(OperatorPtr data) : PhysicalOperator(children(std::move(data))) {
    schema_ = child(0).schema();
}

SingleRowCheck::SingleRowCheck(OperatorPtr data, OperatorPtr counts, std::string countColumn)
    : PhysicalOperator(children(std::move(data), std::move(counts))), countColumn_(std::move(countColumn)) {
    schema_ = child(0).schema();
}

void SingleRowCheck::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    seen_ = 0;
    if (numChildren() < 2) {
        return;
    }
    const auto index = child(1).schema().require(countColumn_);
    while (auto c = child(1).next(ctx)) {
        if (gpu::int64Stats(c->table->view().column(static_cast<cudf::size_type>(index))).max > 1) {
            tooManyRows();
        }
    }
}

std::optional<Chunk> SingleRowCheck::nextImpl(ExecContext& ctx) {
    auto c = child(0).next(ctx);
    if (c && numChildren() < 2) {
        seen_ += c->numRows();
        if (seen_ > 1) {
            tooManyRows();
        }
    }
    return c;
}

GroupRank::GroupRank(OperatorPtr child, std::vector<std::string> keys, std::string output)
    : PhysicalOperator(children(std::move(child))), keys_(std::move(keys)), output_(std::move(output)) {
    schema_ = this->child().schema();
    schema_.add(output_, TypeID::INT64);
}

std::string GroupRank::details() const {
    std::string s = "keys: ";
    for (size_t i = 0; i < keys_.size(); i++) {
        s += (i ? ", " : "") + keys_[i];
    }
    return s + " AS " + output_;
}

void GroupRank::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    lastKeys_.reset();
    lastRank_ = 0;
}

std::optional<Chunk> GroupRank::nextImpl(ExecContext& ctx) {
    auto c = child().next(ctx);
    if (!c) {
        return std::nullopt;
    }
    const auto rows = c->numRows();
    std::vector<cudf::size_type> keyIndices;
    for (const auto& k : keys_) {
        keyIndices.push_back(static_cast<cudf::size_type>(schema_.require(k)));
    }
    auto keys = c->table->view().select(keyIndices);
    // A running sum of ones per group. The last row of the previous chunk goes first, with its rank as
    // its weight: a group that goes on from there goes on counting.
    auto weights = gpu::int64Sequence(1, rows, 0);
    std::unique_ptr<cudf::table> joinedKeys;
    std::unique_ptr<cudf::column> joinedWeights;
    cudf::table_view groupKeys = keys;
    cudf::column_view groupWeights = weights->view();
    if (lastKeys_) {
        joinedKeys = cudf::concatenate(std::vector<cudf::table_view>{lastKeys_->view(), keys}, gpu::stream());
        auto first = gpu::int64Sequence(lastRank_, 1, 0);
        joinedWeights = cudf::concatenate(std::vector<cudf::column_view>{first->view(), weights->view()}, gpu::stream());
        groupKeys = joinedKeys->view();
        groupWeights = joinedWeights->view();
    }
    cudf::groupby::groupby grouped(groupKeys, cudf::null_policy::INCLUDE, cudf::sorted::YES);
    std::vector<cudf::groupby::scan_request> requests(1);
    requests[0].values = groupWeights;
    requests[0].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_scan_aggregation>());
    auto scanned = grouped.scan(requests, gpu::stream());
    auto ranks = std::move(scanned.second[0].results[0]);
    if (ranks->type().id() != cudf::type_id::INT64) {
        throw InternalException("GroupRank: a sum of INT64 is not INT64");
    }
    if (lastKeys_) {
        auto tail = cudf::slice(ranks->view(), {1, rows + 1})[0];
        ranks = std::make_unique<cudf::column>(tail, gpu::stream());
    }
    auto last = cudf::get_element(ranks->view(), rows - 1, gpu::stream());
    lastRank_ = static_cast<cudf::numeric_scalar<int64_t>&>(*last).value(gpu::stream());
    lastKeys_ = std::make_unique<cudf::table>(cudf::slice(keys, {rows - 1, rows})[0], gpu::stream());
    auto columns = c->table->release();
    columns.push_back(std::move(ranks));
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

} // namespace creekdb::processor
