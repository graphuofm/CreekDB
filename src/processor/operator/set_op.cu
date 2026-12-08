#include "processor/operator/set_op.h"

#include <algorithm>

#include <cudf/concatenate.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

#include "common/gpu.h"
#include "expression/detail/kernels.cuh"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/operator/window_runs.h"

namespace creekdb::processor {

using cudf::size_type;

SetOperation::SetOperation(Kind kind, bool all, OperatorPtr left, OperatorPtr right)
    : PhysicalOperator(children(std::move(left), std::move(right))), kind_(kind), all_(all) {
    schema_ = child(0).schema();
    if (child(1).schema().types != schema_.types) {
        throw InternalException("set operation inputs differ in column types");
    }
}

std::string SetOperation::details() const {
    std::string s = kind_ == Kind::INTERSECT ? "INTERSECT" : "EXCEPT";
    s += all_ ? " ALL" : "";
    if (spilledCount_ > 0) {
        s += " (spilled to " + std::to_string(spilledCount_) + " host partitions)";
    }
    return s;
}

void SetOperation::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
    spilledLeft_.reset();
    spilledRight_.reset();
    partition_ = -1;
    spilledCount_ = 0;
}

void SetOperation::closeImpl() {
    spilledLeft_.reset();
    spilledRight_.reset();
    PhysicalOperator::closeImpl();
}

namespace {

std::unique_ptr<cudf::table> setOperationRows(bool except, bool all, const cudf::table_view& left, const cudf::table_view& right) {
    const size_type leftRows = left.num_rows();
    if (leftRows == 0) {
        return std::make_unique<cudf::table>(left, gpu::stream());
    }
    auto rows = right.num_rows() == 0 ? std::make_unique<cudf::table>(left, gpu::stream())
                                      : cudf::concatenate(std::vector<cudf::table_view>{left, right}, gpu::stream());
    const size_type n = rows->num_rows();
    // Stable: in each group of equal rows, those of the left side come first.
    const std::vector<cudf::order> order(static_cast<size_t>(rows->num_columns()), cudf::order::ASCENDING);
    const std::vector<cudf::null_order> nulls(static_cast<size_t>(rows->num_columns()), cudf::null_order::AFTER);
    auto sortedOrder = cudf::stable_sorted_order(rows->view(), order, nulls, gpu::stream());
    auto sorted = gatherTable(rows->view(), sortedOrder->view());
    rows.reset();
    auto runs = runsOf(sorted->view(), n);
    // Rows of the right side before each position.
    rmm::device_uvector<int32_t> rightBefore(static_cast<size_t>(n) + 1, gpu::stream(), gpu::memoryResource());
    auto* before = rightBefore.data();
    const auto* from = sortedOrder->view().data<size_type>();
    kernels::forEach(n + int64_t{1}, [=] __device__(int64_t i) { before[i] = i == 0 ? 0 : (from[i - 1] >= leftRows ? 1 : 0); });
    thrust::inclusive_scan(rmm::exec_policy(gpu::stream(), gpu::memoryResource()), before, before + n + 1, before);
    const auto* id = runs.id.data();
    const auto* starts = runs.starts.data();
    auto keep = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n, [=] __device__(size_type i, bool& out) {
        const int32_t start = starts[id[i]];
        const int32_t onRight = before[starts[id[i] + 1]] - before[start];
        const int32_t k = i - start; // this row is the k-th of its group, from 0
        if (from[i] >= leftRows) {
            out = false;
        } else if (all) {
            out = except ? k >= onRight : k < onRight;
        } else {
            out = k == 0 && (except ? onRight == 0 : onRight > 0);
        }
        return true;
    });
    return cudf::apply_boolean_mask(sorted->view(), keep->view(), gpu::stream());
}

} // namespace

std::unique_ptr<cudf::table> SetOperation::compute(const cudf::table_view& left, const cudf::table_view& right) const {
    return setOperationRows(kind_ == Kind::EXCEPT, all_, left, right);
}

std::optional<Chunk> SetOperation::nextImpl(ExecContext& ctx) {
    if (spilledLeft_) {
        auto like = makeEmptyChunk(schema_);
        while (++partition_ < spilledCount_) {
            auto left = spilledLeft_->load(partition_, like.table->view());
            auto right = spilledRight_->load(partition_, like.table->view());
            spilledLeft_->clear(partition_);
            spilledRight_->clear(partition_);
            auto result = compute(left->view(), right->view());
            if (result->num_rows() > 0) {
                return output(std::move(result));
            }
        }
        return std::nullopt;
    }
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    std::vector<size_type> all(schema_.size());
    for (size_t i = 0; i < all.size(); i++) {
        all[i] = static_cast<size_type>(i);
    }
    const size_t budget = operatorBudget(ctx);
    std::vector<Chunk> held[2];
    size_t bytes = 0;
    auto spill = [&](int side, const cudf::table_view& rows) {
        (side == 0 ? spilledLeft_ : spilledRight_)->addHashed(rows, all);
    };
    for (int side = 0; side < 2; side++) {
        while (auto c = child(static_cast<size_t>(side)).next(ctx)) {
            if (spilledLeft_) {
                spill(side, c->table->view());
                continue;
            }
            bytes += c->table->alloc_size();
            held[side].push_back(std::move(*c));
            if (bytes > budget) {
                spilledCount_ = static_cast<int>(std::min<size_t>(256, std::max<size_t>(8, 8 * bytes / std::max<size_t>(budget, 1))));
                spilledLeft_ = std::make_unique<SpillPartitions>(spilledCount_);
                spilledRight_ = std::make_unique<SpillPartitions>(spilledCount_);
                for (int s = 0; s <= side; s++) {
                    for (auto& h : held[s]) {
                        spill(s, h.table->view());
                    }
                    held[s].clear();
                }
            }
        }
    }
    gpu::stream().sync(); // EE-20: this pipeline's sink is done
    if (spilledLeft_) {
        return nextImpl(ctx);
    }
    auto left = concatChunks(held[0], schema_);
    auto right = concatChunks(held[1], schema_);
    held[0].clear();
    held[1].clear();
    return output(compute(left.table->view(), right.table->view()));
}

} // namespace creekdb::processor
