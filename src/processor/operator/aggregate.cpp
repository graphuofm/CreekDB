#include "processor/operator/aggregate.h"

#include <algorithm>
#include <numeric>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/join.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/sorting.hpp>
#include <cudf/replace.hpp>
#include <cudf/sorting.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "expression/aggregate.h"
#include "expression/expr.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

const char* aggKindName(AggKind kind) {
    switch (kind) {
    case AggKind::COUNT_STAR: return "COUNT_STAR";
    case AggKind::COUNT: return "COUNT";
    case AggKind::SUM: return "SUM";
    case AggKind::AVG: return "AVG";
    case AggKind::MIN: return "MIN";
    case AggKind::MAX: return "MAX";
    case AggKind::COLLECT: return "COLLECT";
    case AggKind::CUSTOM: return "CUSTOM";
    }
    return "?";
}

namespace {

Schema aggregateSchema(const Schema& in, const std::vector<std::string>& keys,
    const std::vector<AggregateSpec>& aggs) {
    Schema s;
    for (const auto& k : keys) {
        s.add(k, in.types[in.require(k)]);
    }
    for (const auto& a : aggs) {
        if (a.kind != AggKind::COUNT_STAR) {
            in.require(a.input);
        }
        s.add(a.output, a.type);
    }
    return s;
}

std::unique_ptr<cudf::column> castTo(std::unique_ptr<cudf::column> col, const LogicalType& type) {
    if (type.isNested() || type.id() == TypeID::ANY) {
        return col;
    }
    auto target = toCudfType(type);
    if (col->type() == target) {
        return col;
    }
    return cudf::cast(col->view(), target, gpu::stream());
}

// The AGGREGATE expression of a spec built without one (operator tests, COUNT subqueries).
creekdb::ExprPtr aggregateExpr(const AggregateSpec& a, const Schema& in) {
    if (a.aggregate) {
        return a.aggregate;
    }
    if (a.kind == AggKind::COUNT_STAR) {
        return expr::aggregate("COUNT_STAR", {}, false);
    }
    if (a.kind == AggKind::CUSTOM) {
        throw InternalException("a CUSTOM aggregate spec needs its AGGREGATE expression");
    }
    auto arg = expr::column(0, in.types[in.require(a.input)], a.input);
    return expr::aggregate(aggKindName(a.kind), {arg}, a.distinct);
}

bool isFloat(const LogicalType& t) {
    return t.id() == TypeID::FLOAT || t.id() == TypeID::DOUBLE;
}

} // namespace

HashAggregate::HashAggregate(OperatorPtr child, std::vector<std::string> keys,
    std::vector<AggregateSpec> aggregates, int64_t batchGroups)
    : PhysicalOperator(children(std::move(child))), keys_(std::move(keys)),
      aggregates_(std::move(aggregates)), batchGroups_(batchGroups) {
    schema_ = aggregateSchema(this->child().schema(), keys_, aggregates_);
    for (auto& a : aggregates_) {
        a.aggregate = aggregateExpr(a, this->child().schema());
    }
    if (batchGroups_ > 0 && (keys_.size() != 1 || keys_[0] != BATCH_COLUMN)) {
        throw InternalException("batched global aggregate must group by the batch column only");
    }
}

std::string HashAggregate::details() const {
    std::string s = "keys: ";
    for (size_t i = 0; i < keys_.size(); i++) {
        s += (i ? ", " : "") + keys_[i];
    }
    s += keys_.empty() ? "-" : "";
    s += "; ";
    for (size_t i = 0; i < aggregates_.size(); i++) {
        const auto& a = aggregates_[i];
        s += (i ? ", " : "") + a.aggregate->aggregate->name + "(" + (a.distinct ? "DISTINCT " : "") +
             a.input + ") AS " + a.output;
    }
    if (spilledCount_ > 0) {
        s += " (spilled to " + std::to_string(spilledCount_) + " host partitions)";
    }
    return s;
}

void HashAggregate::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    done_ = false;
    deterministic_ = ctx.deterministic;
    spilled_.reset();
    spillLike_.reset();
    partition_ = -1;
    spilledCount_ = 0;
    spilledRows_ = false;
    if (batchGroups_ > 0 && ctx.batchSize > 0) {
        batchGroups_ = ctx.batchSize; // KERN-O3: a cached batched plan runs for batches of other sizes
    }
}

void HashAggregate::closeImpl() {
    spilled_.reset();
    spillLike_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> HashAggregate::nextImpl(ExecContext& ctx) {
    if (done_ && !spilled_) {
        return std::nullopt;
    }
    if (!done_) {
        done_ = true;
        auto first = streamable() ? runStreaming(ctx) : runBlocking(ctx);
        gpu::stream().sync(); // EE-20: this pipeline's sink is done
        if (first) {
            return first;
        }
    }
    // One spilled partition per call.
    std::vector<const creekdb::Expr*> aggs;
    for (const auto& a : aggregates_) {
        aggs.push_back(a.aggregate.get());
    }
    while (++partition_ < spilled_->size()) {
        ctx.checkInterrupt();
        auto table = spilled_->load(partition_, spillLike_->view());
        if (table->num_rows() == 0) {
            continue;
        }
        if (spilledRows_) {
            return output(aggregate(table->view()));
        }
        auto columns = table->release();
        creekdb::PartialAggregates part;
        size_t next = 0;
        std::vector<std::unique_ptr<cudf::column>> keyColumns;
        for (size_t k = 0; k < keys_.size(); k++) {
            keyColumns.push_back(std::move(columns[next++]));
        }
        part.keys = std::make_unique<cudf::table>(std::move(keyColumns));
        for (auto count : stateCounts_) {
            std::vector<std::unique_ptr<cudf::column>> state;
            for (size_t i = 0; i < count; i++) {
                state.push_back(std::move(columns[next++]));
            }
            part.states.push_back(std::move(state));
        }
        auto merged = creekdb::mergePartials(part, aggs);
        auto result = creekdb::finalizeAggregates(std::move(merged), aggs);
        return output(finish(std::move(result.keys), std::move(result.values)));
    }
    return std::nullopt;
}

// Partial aggregation (per chunk, merged by key) applies unless a floating-point SUM / AVG of a group
// must see the group's rows together (a sum over all rows has an exact state, which merges), or a custom
// DISTINCT aggregate needs all rows to deduplicate.
bool HashAggregate::streamable() const {
    const auto& in = child().schema();
    for (const auto& a : aggregates_) {
        if ((!keys_.empty() || batchGroups_ > 0) && (a.kind == AggKind::SUM || a.kind == AggKind::AVG) && !a.distinct &&
            isFloat(in.types[in.require(a.input)])) {
            return false;
        }
        if (a.kind == AggKind::CUSTOM && a.distinct) {
            return false;
        }
    }
    return true;
}

// Every aggregate can treat a row as `weight` identical rows without repeating it: COUNT from the
// weights, MIN / MAX and sets from one copy.
bool HashAggregate::weightable() const {
    const auto& in = child().schema();
    for (const auto& a : aggregates_) {
        switch (a.kind) {
        case AggKind::COUNT_STAR:
        case AggKind::COUNT:
        case AggKind::MIN:
        case AggKind::MAX: break;
        case AggKind::SUM:
        case AggKind::AVG:
            if (!a.distinct || isFloat(in.types[in.require(a.input)])) {
                return false;
            }
            break;
        case AggKind::COLLECT:
            if (!a.distinct) {
                return false;
            }
            break;
        case AggKind::CUSTOM: return false;
        }
    }
    return true;
}

std::vector<std::string> HashAggregate::neededColumns() const {
    std::vector<std::string> names = keys_;
    for (const auto& a : aggregates_) {
        if (a.kind != AggKind::COUNT_STAR && std::find(names.begin(), names.end(), a.input) == names.end()) {
            names.push_back(a.input);
        }
    }
    return names;
}

namespace {

// Group keys of a chunk; a global aggregate groups by one constant column.
cudf::table_view groupKeysOf(const cudf::table_view& rows, cudf::size_type numRows, const Schema& in,
    const std::vector<std::string>& keys, std::unique_ptr<cudf::column>& constKey) {
    if (keys.empty()) {
        constKey = gpu::zeroColumn(cudf::data_type{cudf::type_id::INT8}, numRows);
        return cudf::table_view({constKey->view()});
    }
    std::vector<int> idx;
    for (const auto& k : keys) {
        idx.push_back(in.require(k));
    }
    return rows.select(idx);
}

std::vector<creekdb::AggregateInput> inputsOf(const cudf::table_view& rows, const Schema& in, cudf::table_view keys,
    const std::vector<AggregateSpec>& aggs, cudf::column_view weights = {}) {
    std::vector<creekdb::AggregateInput> inputs;
    for (const auto& a : aggs) {
        inputs.push_back({a.aggregate.get(), a.kind == AggKind::COUNT_STAR ? keys.column(0)
                                                                           : rows.column(in.require(a.input)),
            weights});
    }
    return inputs;
}

// All key and state columns of a partial, in order.
cudf::table_view partialView(const creekdb::PartialAggregates& p, size_t numKeys) {
    std::vector<cudf::column_view> views;
    for (size_t k = 0; k < numKeys; k++) {
        views.push_back(p.keys->view().column(static_cast<cudf::size_type>(k)));
    }
    for (const auto& state : p.states) {
        for (const auto& c : state) {
            views.push_back(c->view());
        }
    }
    return cudf::table_view(views);
}

size_t partialBytes(const creekdb::PartialAggregates& p) {
    size_t bytes = p.keys->alloc_size();
    for (const auto& state : p.states) {
        for (const auto& c : state) {
            bytes += c->alloc_size();
        }
    }
    return bytes;
}

} // namespace

struct HashAggregate::Streaming {
    std::vector<const creekdb::Expr*> aggs;
    std::vector<creekdb::PartialAggregates> parts;
    int64_t partRows = 0;
    int64_t limit = 0;
    size_t budget = SIZE_MAX;

    void mergeAll() {
        std::vector<const creekdb::PartialAggregates*> ptrs;
        for (const auto& p : parts) {
            ptrs.push_back(&p);
        }
        auto merged = creekdb::mergePartials(creekdb::concatenatePartials(ptrs), aggs);
        parts.clear();
        parts.push_back(std::move(merged));
        partRows = parts.back().keys->num_rows();
    }
};

void HashAggregate::addFactorized(FactorizedChunk chunk, Streaming& st, ExecContext& ctx) {
    const auto& in = child().schema();
    auto names = neededColumns();
    std::set<std::string> needed(names.begin(), names.end());
    auto addPartial = [&](const cudf::table_view& rows, cudf::size_type n, const Schema& schema,
                          cudf::column_view weights) {
        std::unique_ptr<cudf::column> constKey;
        auto keys = groupKeysOf(rows, n, schema, keys_, constKey);
        st.parts.push_back(creekdb::partialAggregate(keys, inputsOf(rows, schema, keys, aggregates_, weights), keys_.empty()));
        st.partRows += st.parts.back().keys->num_rows();
    };
    const int lastLevel = chunk.numLevels() - 1;
    const bool canWeigh = weightable();
    if (canWeigh && lastLevel > 0 && !chunk.last().isFilled() && chunk.deepestLevel(needed) < lastLevel) {
        // The last level is not needed: aggregate its parents, each weighing its segment length.
        auto segments = chunk.last().lazy->segments();
        const int at = lastLevel - 1;
        Schema columns;
        for (const auto& n : names) {
            columns.add(n, in.types[in.require(n)]);
        }
        auto rows = chunk.materialize(columns, nullptr, at, std::make_pair(segments.begin, segments.end));
        std::unique_ptr<cudf::column> weights = std::move(segments.counts);
        if (auto up = chunk.weightsAt(at)) {
            auto part = cudf::slice(up->view(), {segments.begin, segments.end})[0];
            weights = gpu::saturatingProduct(weights->view(), part); // KERN-A1: no silent wrap
        }
        // Rows without segments are no tuples at all.
        auto kept = gpu::positiveRows(weights->view());
        if (kept->size() == 0) {
            return;
        }
        auto weightsKept = gatherTable(cudf::table_view({weights->view()}), kept->view());
        if (columns.size() == 0) {
            addPartial(cudf::table_view{}, kept->size(), columns, weightsKept->view().column(0));
        } else {
            auto rowsKept = gatherTable(rows.table(), kept->view());
            addPartial(rowsKept->view(), kept->size(), columns, weightsKept->view().column(0));
        }
    } else if (canWeigh || !chunk.hasMultiplicity()) {
        auto rows = chunk.materialize(in, &needed);
        auto weights = chunk.weightsAtLast();
        addPartial(rows.table(), rows.rows, in, weights ? weights->view() : cudf::column_view{});
    } else {
        // Repeated rows, only of the columns aggregated.
        Schema schema;
        for (const auto& n : names) {
            schema.add(n, in.types[in.require(n)]);
        }
        if (schema.size() == 0) {
            schema.add(in.names[0], in.types[0]);
        }
        FlattenCursor cursor(schema);
        cursor.set(std::move(chunk), ctx.chunkRows);
        while (auto piece = cursor.next()) {
            addPartial(piece->table->view(), piece->numRows(), schema, {});
        }
    }
}

std::optional<Chunk> HashAggregate::runStreaming(ExecContext& ctx) {
    const auto& in = child().schema();
    Streaming st;
    for (const auto& a : aggregates_) {
        st.aggs.push_back(a.aggregate.get());
    }
    st.limit = 4 * std::max<int64_t>(1, ctx.chunkRows);
    st.budget = operatorBudget(ctx);
    // Keyed aggregates only: all rows of a group must land in the same partition, and the per-query
    // result of a batched global aggregate is one small row per set anyway.
    const bool maySpill = !keys_.empty() && batchGroups_ == 0;
    auto spillParts = [&]() {
        std::vector<cudf::size_type> keyIdx(keys_.size());
        std::iota(keyIdx.begin(), keyIdx.end(), 0);
        if (!spilled_) {
            size_t bytes = 0;
            for (const auto& p : st.parts) {
                bytes += partialBytes(p);
            }
            int partitions = static_cast<int>(std::min<size_t>(256,
                std::max<size_t>(8, 4 * bytes / std::max<size_t>(st.budget, 1))));
            spilled_ = std::make_unique<SpillPartitions>(partitions);
            spilledCount_ = partitions;
            stateCounts_.clear();
            for (const auto& state : st.parts[0].states) {
                stateCounts_.push_back(state.size());
            }
            spillLike_ = cudf::empty_like(partialView(st.parts[0], keys_.size()));
        }
        for (const auto& p : st.parts) {
            spilled_->addHashed(partialView(p, keys_.size()), keyIdx);
        }
        st.parts.clear();
        st.partRows = 0;
    };
    while (auto c = pullFactorized(0, ctx)) {
        addFactorized(std::move(*c), st, ctx);
        if (st.parts.size() > 1 && st.partRows > st.limit) {
            st.mergeAll();
        }
        if (maySpill && !st.parts.empty()) {
            size_t bytes = 0;
            for (const auto& p : st.parts) {
                bytes += partialBytes(p);
            }
            if (spilled_ || bytes > st.budget) {
                spillParts();
            }
        }
    }
    if (spilled_) {
        return std::nullopt; // partitions in nextImpl
    }
    if (st.parts.empty()) {
        // No input: partial states of an empty chunk.
        Chunk empty = makeEmptyChunk(in);
        std::unique_ptr<cudf::column> constKey;
        auto rows = empty.table->view();
        auto keys = groupKeysOf(rows, 0, in, keys_, constKey);
        st.parts.push_back(creekdb::partialAggregate(keys, inputsOf(rows, in, keys, aggregates_)));
    } else if (st.parts.size() > 1) {
        st.mergeAll();
    }
    auto result = creekdb::finalizeAggregates(std::move(st.parts[0]), st.aggs);
    return output(finish(std::move(result.keys), std::move(result.values)));
}

// Rows of a group are needed together (floating-point sums by key, custom DISTINCT): past the budget they go
// to host partitions by key, so a partition holds whole groups. Without keys (custom DISTINCT) there is one group.
std::optional<Chunk> HashAggregate::runBlocking(ExecContext& ctx) {
    const auto& in = child().schema();
    const size_t budget = operatorBudget(ctx);
    std::vector<Chunk> chunks;
    size_t bytes = 0;
    std::vector<cudf::size_type> keyIdx;
    for (const auto& k : keys_) {
        keyIdx.push_back(in.require(k));
    }
    while (auto c = child().next(ctx)) {
        if (spilled_) {
            spilled_->addHashed(c->table->view(), keyIdx);
            continue;
        }
        bytes += c->table->alloc_size();
        chunks.push_back(std::move(*c));
        if (bytes <= budget || batchGroups_ > 0 || keys_.empty()) {
            continue;
        }
        int partitions = static_cast<int>(std::min<size_t>(256,
            std::max<size_t>(8, 4 * bytes / std::max<size_t>(budget, 1))));
        spilled_ = std::make_unique<SpillPartitions>(partitions);
        spilledCount_ = partitions;
        spilledRows_ = true;
        spillLike_ = cudf::empty_like(chunks[0].table->view());
        for (auto& x : chunks) {
            spilled_->addHashed(x.table->view(), keyIdx);
        }
        chunks.clear();
    }
    if (spilled_) {
        return std::nullopt;
    }
    auto input = concatChunks(chunks, in);
    return output(aggregate(input.table->view()));
}

std::unique_ptr<cudf::table> HashAggregate::aggregate(const cudf::table_view& input) {
    const auto& in = child().schema();
    std::unique_ptr<cudf::column> constKey;
    auto keys = groupKeysOf(input, input.num_rows(), in, keys_, constKey);
    auto result = creekdb::groupByAggregate(keys, inputsOf(input, in, keys, aggregates_));
    return finish(std::move(result.keys), std::move(result.values));
}

std::unique_ptr<cudf::table> HashAggregate::finish(std::unique_ptr<cudf::table> groupKeys,
    std::vector<std::unique_ptr<cudf::column>> aggColumns) {
    const auto groups = groupKeys->num_rows();
    for (size_t i = 0; i < aggregates_.size(); i++) {
        aggColumns[i] = castTo(std::move(aggColumns[i]), aggregates_[i].type);
    }

    std::vector<std::unique_ptr<cudf::column>> out;
    if (!keys_.empty()) {
        out = groupKeys->release();
    }
    for (auto& c : aggColumns) {
        out.push_back(std::move(c));
    }
    auto table = std::make_unique<cudf::table>(std::move(out));
    if (deterministic_) {
        // EE-34: hash tables emit groups in whatever order threads inserted them, and sets in any
        // order: groups by key, COLLECT(DISTINCT) elements sorted.
        auto columns = table->release();
        for (size_t i = 0; i < aggregates_.size(); i++) {
            auto& c = columns[keys_.size() + i];
            if (aggregates_[i].kind == AggKind::COLLECT && aggregates_[i].distinct) {
                c = cudf::lists::sort_lists(cudf::lists_column_view(c->view()), cudf::order::ASCENDING,
                    cudf::null_order::AFTER, gpu::stream());
            }
        }
        table = std::make_unique<cudf::table>(std::move(columns));
        if (!keys_.empty() && groups > 1) {
            // Nested keys do not order: among equal orderable keys the groups stay in input order.
            std::vector<cudf::column_view> orderable;
            for (size_t i = 0; i < keys_.size(); i++) {
                auto column = table->view().column(static_cast<cudf::size_type>(i));
                if (!cudf::is_nested(column.type())) {
                    orderable.push_back(column);
                }
            }
            if (!orderable.empty()) {
                table = cudf::stable_sort_by_key(table->view(), cudf::table_view(orderable), {},
                    std::vector<cudf::null_order>(orderable.size(), cudf::null_order::AFTER), gpu::stream());
            }
        }
    }

    if (keys_.empty() && groups == 0) {
        // Global aggregate over no rows: one row of defaults.
        std::vector<std::unique_ptr<cudf::column>> row;
        for (const auto& a : aggregates_) {
            bool isCount = a.kind == AggKind::COUNT || a.kind == AggKind::COUNT_STAR;
            row.push_back(makeColumn({isCount ? Value::fixed(a.type, int64_t{0}) : Value::null(a.type)},
                a.type));
        }
        return std::make_unique<cudf::table>(std::move(row));
    }
    if (batchGroups_ > 0) {
        // One row per parameter set: row q of the output is the group with key q, or defaults.
        auto qs = table->view().column(0);
        cudf::numeric_scalar<int32_t> none(-1, true, gpu::stream());
        auto map = cudf::make_column_from_scalar(none, static_cast<cudf::size_type>(batchGroups_),
            gpu::stream());
        auto rows = sequenceColumn(groups);
        auto rows32 = cudf::cast(rows->view(), cudf::data_type{cudf::type_id::INT32}, gpu::stream());
        auto scattered = cudf::scatter(cudf::table_view({rows32->view()}), qs,
            cudf::table_view({map->view()}), gpu::stream());
        auto placed = gatherTable(table->view(), scattered->view().column(0), true);
        auto columns = placed->release();
        columns[0] = sequenceColumn(static_cast<cudf::size_type>(batchGroups_));
        for (size_t i = 0; i < aggregates_.size(); i++) {
            const auto& a = aggregates_[i];
            if (a.kind == AggKind::COUNT || a.kind == AggKind::COUNT_STAR) {
                cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream());
                columns[i + 1] = cudf::replace_nulls(columns[i + 1]->view(), zero, gpu::stream());
            }
        }
        return std::make_unique<cudf::table>(std::move(columns));
    }
    return table;
}

} // namespace creekdb::processor
