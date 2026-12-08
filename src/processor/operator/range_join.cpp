#include "processor/operator/range_join.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <algorithm>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "processor/spill.h"

namespace creekdb::processor {

static bool isFloat(const cudf::column_view& c) {
    return c.type().id() == cudf::type_id::FLOAT32 || c.type().id() == cudf::type_id::FLOAT64;
}

RangeJoin::RangeJoin(OperatorPtr probe, OperatorPtr build, std::string buildKey,
    std::optional<RangeBound> lower, std::optional<RangeBound> upper)
    : PhysicalOperator(children(std::move(probe), std::move(build))), buildKey_(std::move(buildKey)),
      lower_(std::move(lower)), upper_(std::move(upper)) {
    schema_ = child(0).schema();
    const auto& b = child(1).schema();
    b.require(buildKey_);
    for (size_t i = 0; i < b.size(); i++) {
        schema_.add(b.names[i], b.types[i]);
    }
    if (!lower_ && !upper_) {
        throw InternalException("range join without bounds");
    }
}

std::string RangeJoin::details() const {
    std::string s;
    if (lower_) {
        s += lower_->value->toString() + (lower_->inclusive ? " <= " : " < ");
    }
    s += buildKey_;
    if (upper_) {
        s += (upper_->inclusive ? " <= " : " < ") + upper_->value->toString();
    }
    return s;
}

void RangeJoin::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    auto build = drainChild(1, ctx);
    auto key = columnIndex(build, buildKey_);
    auto valid = cudf::drop_nulls(build.table->view(), std::vector<cudf::size_type>{key}, gpu::stream());
    if (isFloat(valid->view().column(key))) {
        // No comparison with NaN holds; sorted, it would pass for the largest value.
        valid = cudf::drop_nans(valid->view(), std::vector<cudf::size_type>{key}, gpu::stream());
    }
    auto order = cudf::sorted_order(valid->view().select({key}), {cudf::order::ASCENDING},
        {cudf::null_order::AFTER}, gpu::stream());
    sorted_ = makeChunk(gatherTable(valid->view(), order->view()), child(1).schema());
}

void RangeJoin::closeImpl() {
    sorted_ = Chunk{};
    probe_.reset();
    start_.reset();
    counts_.reset();
    prefix_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> RangeJoin::nextImpl(ExecContext& ctx) {
    const cudf::data_type i32{cudf::type_id::INT32}, i64{cudf::type_id::INT64};
    cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
    for (;;) {
        if (!probe_ || nextRow_ >= probe_->numRows()) {
            auto probe = child(0).next(ctx);
            if (!probe) {
                probe_.reset();
                return std::nullopt;
            }
            probe_ = std::move(probe);
            nextRow_ = 0;
            const auto n = probe_->numRows();
            if (n == 0) {
                continue;
            }
            const auto m = sorted_.numRows();
            auto keys = cudf::table_view({sorted_.table->view().column(columnIndex(sorted_, buildKey_))});
            // Range [start, end) of every probe row in the sorted build keys.
            auto bound = [&](const std::optional<RangeBound>& b, bool lowerSide) -> std::unique_ptr<cudf::column> {
                if (!b) {
                    cudf::numeric_scalar<int32_t> v(lowerSide ? 0 : m, true, gpu::stream());
                    return cudf::make_column_from_scalar(v, n, gpu::stream());
                }
                auto values = b->value->evaluate(*probe_, ctx);
                if (isFloat(values->view())) {
                    values = cudf::column_nans_to_nulls(values->view(), gpu::stream()); // as NULL: matches nothing
                }
                auto needles = cudf::table_view({values->view()});
                // key > v: first key > v (upper_bound); key >= v: first key >= v (lower_bound);
                // key < v: first key >= v (lower_bound); key <= v: first key > v (upper_bound).
                bool upperBound = lowerSide ? !b->inclusive : b->inclusive;
                auto pos = upperBound ? cudf::upper_bound(keys, needles, {cudf::order::ASCENDING},
                                            {cudf::null_order::AFTER}, gpu::stream())
                                      : cudf::lower_bound(keys, needles, {cudf::order::ASCENDING},
                                            {cudf::null_order::AFTER}, gpu::stream());
                if (values->null_count() > 0) {
                    // A NULL bound matches nothing: an empty range.
                    cudf::numeric_scalar<int32_t> empty(lowerSide ? m : 0, true, gpu::stream());
                    auto isValid = cudf::is_valid(values->view(), gpu::stream());
                    pos = cudf::copy_if_else(pos->view(), empty, isValid->view(), gpu::stream());
                }
                return pos;
            };
            start_ = bound(lower_, true);
            auto end = bound(upper_, false);
            auto diff = cudf::binary_operation(end->view(), start_->view(), cudf::binary_operator::SUB, i32, gpu::stream());
            counts_ = cudf::binary_operation(diff->view(), zero, cudf::binary_operator::NULL_MAX, i32, gpu::stream());
            auto wide = cudf::cast(counts_->view(), i64, gpu::stream());
            prefix_ = cudf::scan(wide->view(), *cudf::make_sum_aggregation<cudf::scan_aggregation>(),
                cudf::scan_type::INCLUSIVE, cudf::null_policy::EXCLUDE, gpu::stream());
        }
        // The next piece: probe rows whose pairs stay within the limit (at least one row, whose pairs
        // are at most the build side, so they fit the column size).
        const auto n = probe_->numRows();
        const int64_t width = static_cast<int64_t>(probe_->table->num_columns() + sorted_.table->num_columns()) * 8;
        const int64_t limit = std::max<int64_t>(1, std::min<int64_t>(std::max<int64_t>(1, ctx.chunkRows) * 16,
            static_cast<int64_t>(operatorBudget(ctx)) / (2 * width)));
        const auto valueAt = [&](cudf::size_type row) {
            auto s = cudf::get_element(prefix_->view(), row, gpu::stream());
            return static_cast<cudf::numeric_scalar<int64_t>&>(*s).value(gpu::stream());
        };
        const int64_t base = nextRow_ == 0 ? 0 : valueAt(nextRow_ - 1);
        cudf::numeric_scalar<int64_t> target(base + limit, true, gpu::stream());
        auto needle = cudf::make_column_from_scalar(target, 1, gpu::stream());
        auto posColumn = cudf::upper_bound(cudf::table_view({prefix_->view()}), cudf::table_view({needle->view()}),
            {cudf::order::ASCENDING}, {cudf::null_order::AFTER}, gpu::stream());
        auto posScalar = cudf::get_element(posColumn->view(), 0, gpu::stream());
        cudf::size_type endRow = static_cast<cudf::numeric_scalar<int32_t>&>(*posScalar).value(gpu::stream());
        endRow = std::clamp<cudf::size_type>(endRow, nextRow_ + 1, n);
        const auto probeView = cudf::slice(probe_->table->view(), {nextRow_, endRow}, gpu::stream())[0];
        const auto startView = cudf::slice(start_->view(), {nextRow_, endRow}, gpu::stream())[0];
        const auto countsView = cudf::slice(counts_->view(), {nextRow_, endRow}, gpu::stream())[0];
        const int64_t total = valueAt(endRow - 1) - base;
        nextRow_ = endRow;
        if (total == 0) {
            continue;
        }
        // Expansion: probe row i repeated counts[i] times; its j-th copy reads build row start[i] + j.
        auto inclusive = cudf::scan(countsView, *cudf::make_sum_aggregation<cudf::scan_aggregation>(),
            cudf::scan_type::INCLUSIVE, cudf::null_policy::EXCLUDE, gpu::stream());
        auto exclusive = cudf::binary_operation(inclusive->view(), countsView, cudf::binary_operator::SUB, i32,
            gpu::stream());
        auto helper = cudf::table_view({startView, exclusive->view()});
        auto repeatedHelper = cudf::repeat(helper, countsView, gpu::stream());
        auto rows = static_cast<cudf::size_type>(repeatedHelper->num_rows());
        cudf::numeric_scalar<int32_t> s0(0, true, gpu::stream());
        auto seq = cudf::sequence(rows, s0, gpu::stream());
        auto within = cudf::binary_operation(seq->view(), repeatedHelper->view().column(1), cudf::binary_operator::SUB,
            i32, gpu::stream());
        auto buildIdx = cudf::binary_operation(within->view(), repeatedHelper->view().column(0),
            cudf::binary_operator::ADD, i32, gpu::stream());
        auto left = cudf::repeat(probeView, countsView, gpu::stream());
        auto right = gatherTable(sorted_.table->view(), buildIdx->view());
        auto columns = left->release();
        for (auto& c : right->release()) {
            columns.push_back(std::move(c));
        }
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
}

} // namespace creekdb::processor
