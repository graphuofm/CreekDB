#include "processor/operator/order_by.h"

#include <algorithm>
#include <limits>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/groupby.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/replace.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "processor/operator/batch_util.h"

namespace creekdb::processor {

// skip + limit, however large both are.
static int64_t endOf(int64_t skip, int64_t limit) {
    return limit > std::numeric_limits<int64_t>::max() - skip ? std::numeric_limits<int64_t>::max() : skip + limit;
}

// Rows to keep: lo <= pos < lo + n, where lo / n are constants or per-row columns (NULL or a
// negative count: nothing; no limit: n < 0 and no column).
static std::unique_ptr<cudf::column> keepMask(const cudf::table_view& rows, const Schema& schema,
    const cudf::column_view& pos, int64_t skip, int64_t limit, const std::string& skipColumn,
    const std::string& limitColumn) {
    if (skipColumn.empty() && limitColumn.empty()) {
        return inRange(pos, skip, limit < 0 ? -1 : endOf(skip, limit));
    }
    const cudf::data_type i64{cudf::type_id::INT64}, b8{cudf::type_id::BOOL8};
    std::unique_ptr<cudf::column> lo;
    if (skipColumn.empty()) {
        lo = constantColumn(Value(skip), pos.size());
    } else {
        lo = cudf::cast(rows.column(schema.require(skipColumn)), i64, gpu::stream());
    }
    auto geLo = cudf::binary_operation(pos, lo->view(), cudf::binary_operator::GREATER_EQUAL, b8, gpu::stream());
    if (limitColumn.empty() && limit < 0) {
        return geLo;
    }
    std::unique_ptr<cudf::column> n;
    if (limitColumn.empty()) {
        n = constantColumn(Value(limit), pos.size());
    } else {
        n = cudf::cast(rows.column(schema.require(limitColumn)), i64, gpu::stream());
    }
    // pos - lo < n: lo + n may not fit.
    auto rank = cudf::binary_operation(pos, lo->view(), cudf::binary_operator::SUB, i64, gpu::stream());
    auto ltHi = cudf::binary_operation(rank->view(), n->view(), cudf::binary_operator::LESS, b8, gpu::stream());
    auto both = cudf::binary_operation(geLo->view(), ltHi->view(), cudf::binary_operator::NULL_LOGICAL_AND, b8,
        gpu::stream());
    cudf::numeric_scalar<bool> no(false, true, gpu::stream());
    return cudf::replace_nulls(both->view(), no, gpu::stream());
}

// ---- OrderBy / TopK --------------------------------------------------------------------------

OrderBy::OrderBy(OperatorPtr child, std::vector<SortKey> keys, int64_t skip, int64_t limit,
    bool batched)
    : PhysicalOperator(children(std::move(child))), keys_(std::move(keys)), skip_(skip),
      limit_(limit), batched_(batched) {
    schema_ = this->child().schema();
    for (const auto& k : keys_) {
        schema_.require(k.column);
    }
    if (batched_ && (keys_.empty() || keys_[0].column != BATCH_COLUMN)) {
        throw InternalException("batched ORDER BY must sort by the batch column first");
    }
}

std::string OrderBy::details() const {
    std::string s;
    for (size_t i = 0; i < keys_.size(); i++) {
        s += (i ? ", " : "") + keys_[i].column + (keys_[i].ascending ? "" : " DESC");
        if (!keys_[i].nullsLargest) {
            s += keys_[i].ascending ? " NULLS FIRST" : " NULLS LAST";
        }
    }
    if (skip_ > 0) {
        s += "; SKIP " + std::to_string(skip_);
    }
    if (limit_ >= 0) {
        s += "; LIMIT " + std::to_string(limit_);
    }
    if (batched_ && (skip_ > 0 || limit_ >= 0)) {
        s += " per query";
    }
    if (spilledCount_ > 0) {
        s += " (spilled to " + std::to_string(spilledCount_) + " host partitions)";
    } else if (plannedPartitions_ > 0) {
        s += " (spill planned: " + std::to_string(plannedPartitions_) + " host partitions)";
    }
    return s;
}

std::string Distinct::details() const {
    return spilledCount_ > 0       ? "spilled to " + std::to_string(spilledCount_) + " host partitions"
           : plannedPartitions_ > 0 ? "spill planned: " + std::to_string(plannedPartitions_) + " host partitions"
                                    : "";
}

int64_t rowCountValue(const Value& v, const char* what) {
    const auto fail = [&] {
        return BinderException(std::string("The number of rows to ") + what + " must be a non-negative integer.");
    };
    if (v.isNull()) {
        throw fail();
    }
    constexpr auto max = std::numeric_limits<int64_t>::max();
    __int128 n = 0;
    switch (v.type().id()) {
    case TypeID::INT8: n = v.get<int8_t>(); break;
    case TypeID::INT16: n = v.get<int16_t>(); break;
    case TypeID::INT32: n = v.get<int32_t>(); break;
    case TypeID::INT64: n = v.get<int64_t>(); break;
    case TypeID::INT128: n = v.get<__int128>(); break;
    case TypeID::UINT8: n = v.get<uint8_t>(); break;
    case TypeID::UINT16: n = v.get<uint16_t>(); break;
    case TypeID::UINT32: n = v.get<uint32_t>(); break;
    case TypeID::UINT64: n = v.get<uint64_t>(); break;
    default: throw fail();
    }
    if (n < 0) {
        throw fail();
    }
    return n > max ? max : static_cast<int64_t>(n);
}

int64_t rowCountParameter(const ExecContext& ctx, const std::string& name, const char* what) {
    if (!ctx.parameters) {
        throw BinderException("Parameter " + name + " not found.");
    }
    auto it = ctx.parameters->find(name);
    if (it == ctx.parameters->end()) {
        throw BinderException("Parameter " + name + " not found.");
    }
    return rowCountValue(it->second, what);
}

void OrderBy::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    if (!skipParameter_.empty()) {
        skip_ = rowCountParameter(ctx, skipParameter_, "skip");
    }
    if (!limitParameter_.empty()) {
        limit_ = rowCountParameter(ctx, limitParameter_, "limit");
    }
    done_ = false;
    spilled_.reset();
    partition_ = -1;
    spilledCount_ = 0;
}

void OrderBy::closeImpl() {
    spilled_.reset();
    PhysicalOperator::closeImpl();
}

Chunk OrderBy::sortAndCut(const Chunk& chunk, int64_t skip, int64_t limit) const {
    auto view = chunk.table->view();
    std::vector<int> idx;
    std::vector<cudf::order> order;
    std::vector<cudf::null_order> nulls;
    for (const auto& k : keys_) {
        idx.push_back(schema_.require(k.column));
        order.push_back(k.ascending ? cudf::order::ASCENDING : cudf::order::DESCENDING);
        nulls.push_back(k.nullOrder());
    }
    auto sortedOrder = cudf::stable_sorted_order(view.select(idx), order, nulls, gpu::stream());
    const auto n = chunk.numRows();
    if (!batched_ || (skip == 0 && limit < 0 && skipColumn_.empty() && limitColumn_.empty())) {
        auto begin = static_cast<cudf::size_type>(std::min<int64_t>(skip, n));
        auto end = limit < 0 ? n : static_cast<cudf::size_type>(std::min<int64_t>(n, endOf(skip, limit)));
        auto slice = cudf::slice(sortedOrder->view(), {begin, end})[0];
        return output(gatherTable(view, slice));
    }
    // Per parameter set: keep rows whose rank within their batch-column run is in range.
    auto sorted = gatherTable(view, sortedOrder->view());
    auto rank = rowNumberInRuns(sorted->view().column(schema_.require(BATCH_COLUMN)));
    auto mask = keepMask(sorted->view(), schema_, rank->view(), skip, limit, skipColumn_, limitColumn_);
    return output(cudf::apply_retention_mask(sorted->view(), mask->view(), gpu::stream()));
}

std::optional<Chunk> OrderBy::nextImpl(ExecContext& ctx) {
    if (spilled_) {
        // Next range partition, sorted on its own.
        auto like = makeEmptyChunk(schema_);
        while (++partition_ < spilled_->size()) {
            auto part = spilled_->load(partition_, like.table->view());
            if (part->num_rows() > 0) {
                return sortAndCut(makeChunk(std::move(part), schema_), 0, -1);
            }
        }
        return std::nullopt;
    }
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    const bool fullSort = skip_ == 0 && limit_ < 0 && skipColumn_.empty() && limitColumn_.empty();
    if (fullSort) {
        // Collect; past the budget, range-partition everything to host memory.
        const size_t budget = operatorBudget(ctx);
        std::vector<Chunk> pending;
        size_t bytes = 0;
        std::unique_ptr<cudf::table> splitters;
        std::vector<int> keyIdx;
        std::vector<cudf::order> order;
        std::vector<cudf::null_order> nulls;
        for (const auto& k : keys_) {
            keyIdx.push_back(schema_.require(k.column));
            order.push_back(k.ascending ? cudf::order::ASCENDING : cudf::order::DESCENDING);
            nulls.push_back(k.nullOrder());
        }
        auto spill = [&](const Chunk& c) {
            auto pos = cudf::upper_bound(splitters->view(), c.table->view().select(keyIdx), order, nulls,
                gpu::stream());
            spilled_->addRanged(c.table->view(), pos->view());
        };
        while (auto c = child().next(ctx)) {
            if (spilled_) {
                spill(*c);
                continue;
            }
            bytes += c->table->alloc_size();
            pending.push_back(std::move(*c));
            if (bytes > budget) {
                // Splitters: evenly spaced keys of the rows so far, in sort order.
                auto sample = concatChunks(pending, schema_);
                // PL-65: the planner knows the whole input; this point only its start.
                int partitions = plannedPartitions_ > 0 ? plannedPartitions_
                                                        : static_cast<int>(std::min<size_t>(256, std::max<size_t>(8, 4 * bytes / std::max<size_t>(budget, 1))));
                auto sorted = cudf::sort(sample.table->view().select(keyIdx), order, nulls, gpu::stream());
                auto n = sorted->num_rows();
                std::vector<Value> positions;
                for (int p = 1; p < partitions; p++) {
                    positions.emplace_back(static_cast<int64_t>(static_cast<int64_t>(n) * p / partitions));
                }
                auto map = makeColumn(positions, TypeID::INT64);
                splitters = gatherTable(sorted->view(), map->view());
                spilled_ = std::make_unique<SpillPartitions>(partitions);
                spilledCount_ = partitions;
                spill(sample);
                pending.clear();
            }
        }
        gpu::stream().sync(); // EE-20: this pipeline's sink is done
        if (spilled_) {
            done_ = false;
            return nextImpl(ctx);
        }
        auto all = concatChunks(pending, schema_);
        return sortAndCut(all, skip_, limit_);
    }
    if (limit_ < 0 || !skipColumn_.empty() || !limitColumn_.empty()) {
        auto all = drainChild(0, ctx);
        return sortAndCut(all, skip_, limit_);
    }
    // Top-k: keep at most skip + limit rows (per query) while the input streams in.
    const int64_t keep = endOf(skip_, limit_);
    std::vector<Chunk> pending;
    int64_t pendingRows = 0;
    while (auto c = child().next(ctx)) {
        pendingRows += c->numRows();
        pending.push_back(std::move(*c));
        if (pendingRows > std::max<int64_t>(ctx.chunkRows, keep > std::numeric_limits<int64_t>::max() / 4 ? keep : 4 * keep)) {
            auto merged = concatChunks(pending, schema_);
            pending.push_back(sortAndCut(merged, 0, keep));
            pendingRows = pending.back().numRows();
        }
    }
    auto all = concatChunks(pending, schema_);
    return sortAndCut(all, skip_, limit_);
}

// ---- Limit -----------------------------------------------------------------------------------

Limit::Limit(OperatorPtr child, int64_t skip, int64_t limit, bool batched)
    : PhysicalOperator(children(std::move(child))), skip_(skip), limit_(limit), batched_(batched) {
    schema_ = this->child().schema();
    if (batched_) {
        schema_.require(BATCH_COLUMN);
    }
}

std::string Limit::details() const {
    std::string s;
    if (skip_ > 0) {
        s += "SKIP " + std::to_string(skip_);
    }
    if (limit_ >= 0) {
        s += (s.empty() ? "" : " ") + std::string("LIMIT ") + std::to_string(limit_);
    }
    return s + (batched_ ? " per query" : "");
}

void Limit::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    if (!skipParameter_.empty()) {
        skip_ = rowCountParameter(ctx, skipParameter_, "skip");
    }
    if (!limitParameter_.empty()) {
        limit_ = rowCountParameter(ctx, limitParameter_, "limit");
    }
    seen_ = 0;
    // KERN-E10: only the first skip + limit rows of the child are read.
    child().needRows(!batched_ && limit_ >= 0 ? endOf(skip_, limit_) : -1);
    if (batched_) {
        cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream());
        seenPerQuery_ = cudf::make_column_from_scalar(zero,
            static_cast<cudf::size_type>(ctx.batchSize), gpu::stream());
    }
}

std::optional<Chunk> Limit::nextImpl(ExecContext& ctx) {
    if (!batched_) {
        while (true) {
            if (limit_ >= 0 && seen_ >= endOf(skip_, limit_)) {
                return std::nullopt; // stop pulling: upstream work ends here
            }
            auto chunk = child().next(ctx);
            if (!chunk) {
                return std::nullopt;
            }
            const int64_t n = chunk->numRows();
            const int64_t begin = std::clamp<int64_t>(skip_ - seen_, 0, n);
            const int64_t end = limit_ < 0 ? n : std::clamp<int64_t>(endOf(skip_, limit_) - seen_, 0, n);
            seen_ += n;
            if (begin >= end) {
                continue;
            }
            if (begin == 0 && end == n) {
                return chunk;
            }
            auto view = cudf::slice(chunk->table->view(), {static_cast<cudf::size_type>(begin),
                                                               static_cast<cudf::size_type>(end)})[0];
            return output(std::make_unique<cudf::table>(view, gpu::stream()));
        }
    }
    auto chunk = child().next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    const int q = schema_.require(BATCH_COLUMN);
    auto view = chunk->table->view();
    auto order = cudf::stable_sorted_order(view.select({q}), {cudf::order::ASCENDING},
        {cudf::null_order::AFTER}, gpu::stream());
    auto sorted = gatherTable(view, order->view());
    auto sq = sorted->view().column(q);
    auto rank = rowNumberInRuns(sq);
    // Position of each row among its query's rows so far.
    auto base = gatherTable(cudf::table_view({seenPerQuery_->view()}), sq);
    auto pos = cudf::binary_operation(rank->view(), base->view().column(0), cudf::binary_operator::ADD,
        cudf::data_type{cudf::type_id::INT64}, gpu::stream());
    auto mask = keepMask(sorted->view(), schema_, pos->view(), skip_, limit_, skipColumn_, limitColumn_);
    // seen[q] = 1 + the largest position of q in this chunk (keys are unique after the groupby).
    cudf::numeric_scalar<int64_t> one(1, true, gpu::stream());
    auto next = cudf::binary_operation(pos->view(), one, cudf::binary_operator::ADD,
        cudf::data_type{cudf::type_id::INT64}, gpu::stream());
    cudf::groupby::groupby gb(cudf::table_view({sq}), cudf::null_policy::EXCLUDE, cudf::sorted::YES);
    std::vector<cudf::groupby::aggregation_request> req(1);
    req[0].values = next->view();
    req[0].aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
    auto [keys, maxes] = gb.aggregate(req, gpu::stream());
    seenPerQuery_ = std::move(cudf::scatter(cudf::table_view({maxes[0].results[0]->view()}),
        keys->view().column(0), cudf::table_view({seenPerQuery_->view()}), gpu::stream())
                                  ->release()[0]);
    return output(cudf::apply_retention_mask(sorted->view(), mask->view(), gpu::stream()));
}

// ---- Distinct --------------------------------------------------------------------------------

Distinct::Distinct(OperatorPtr child) : PhysicalOperator(children(std::move(child))) {
    schema_ = this->child().schema();
}

void Distinct::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
    spilled_.reset();
    partition_ = -1;
    spilledCount_ = 0;
}

void Distinct::closeImpl() {
    spilled_.reset();
    PhysicalOperator::closeImpl();
}

static std::unique_ptr<cudf::table> distinctRows(const cudf::table_view& t) {
    std::vector<cudf::size_type> keys(t.num_columns());
    for (cudf::size_type i = 0; i < t.num_columns(); i++) {
        keys[i] = i;
    }
    return cudf::stable_distinct(t, keys, cudf::duplicate_keep_option::KEEP_FIRST,
        cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream());
}

std::optional<Chunk> Distinct::nextImpl(ExecContext& ctx) {
    std::vector<cudf::size_type> all(schema_.size());
    for (size_t i = 0; i < all.size(); i++) {
        all[i] = static_cast<cudf::size_type>(i);
    }
    if (spilled_) {
        auto like = makeEmptyChunk(schema_);
        while (++partition_ < spilled_->size()) {
            auto part = spilled_->load(partition_, like.table->view());
            if (part->num_rows() > 0) {
                return output(distinctRows(part->view()));
            }
        }
        return std::nullopt;
    }
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    const size_t budget = operatorBudget(ctx);
    std::vector<Chunk> parts;
    size_t bytes = 0;
    if (plannedPartitions_ > 0) {
        spilled_ = std::make_unique<SpillPartitions>(plannedPartitions_);
        spilledCount_ = plannedPartitions_;
    }
    while (auto c = child().next(ctx)) {
        auto d = distinctRows(c->table->view());
        if (spilled_) {
            spilled_->addHashed(d->view(), all);
            continue;
        }
        bytes += d->alloc_size();
        parts.push_back(output(std::move(d)));
        if (bytes > budget) {
            int partitions = static_cast<int>(std::min<size_t>(256, std::max<size_t>(8, 4 * bytes / std::max<size_t>(budget, 1))));
            spilled_ = std::make_unique<SpillPartitions>(partitions);
            spilledCount_ = partitions;
            for (auto& p : parts) {
                spilled_->addHashed(p.table->view(), all);
            }
            parts.clear();
        }
    }
    gpu::stream().sync(); // EE-20: this pipeline's sink is done
    if (spilled_) {
        return nextImpl(ctx);
    }
    auto merged = concatChunks(parts, schema_);
    return output(distinctRows(merged.table->view()));
}

// ---- UnionAll --------------------------------------------------------------------------------

static Schema unionSchema(const std::vector<OperatorPtr>& inputs, std::vector<std::string> names) {
    if (inputs.empty()) {
        throw InternalException("union without inputs");
    }
    Schema s;
    const auto& first = inputs[0]->schema();
    if (names.size() != first.size()) {
        throw InternalException("union: wrong number of names");
    }
    for (size_t i = 0; i < names.size(); i++) {
        s.add(std::move(names[i]), first.types[i]);
    }
    for (const auto& in : inputs) {
        if (in->schema().types != s.types) {
            throw InternalException("union inputs differ in column types");
        }
    }
    return s;
}

UnionAll::UnionAll(std::vector<OperatorPtr> inputs, std::vector<std::string> names)
    : PhysicalOperator(unionSchema(inputs, std::move(names)), {}) {
    children_ = std::move(inputs);
}

void UnionAll::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    current_ = 0;
}

std::optional<Chunk> UnionAll::nextImpl(ExecContext& ctx) {
    while (current_ < numChildren()) {
        if (auto c = child(current_).next(ctx)) {
            return output(std::move(c->table));
        }
        current_++;
    }
    return std::nullopt;
}

} // namespace creekdb::processor
