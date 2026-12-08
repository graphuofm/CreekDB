#include "processor/factorized.h"

#include <algorithm>
#include <limits>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/reduction.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

namespace {


std::shared_ptr<cudf::column> shareColumn(std::unique_ptr<cudf::column> c) {
    return std::shared_ptr<cudf::column>(std::move(c));
}

std::unique_ptr<cudf::column> gatherColumn(const cudf::column_view& col, const cudf::column_view& map) {
    auto t = gatherTable(cudf::table_view({col}), map);
    return std::move(t->release()[0]);
}

// Placeholder of a column nobody reads.
cudf::column_view placeholder(cudf::size_type rows) {
    return cudf::column_view(cudf::data_type{cudf::type_id::EMPTY}, rows, nullptr, nullptr, rows);
}

} // namespace

void FactorLevel::ensureFilled() {
    if (!lazy) {
        return;
    }
    auto computing = std::move(lazy);
    lazy.reset();
    computing->fill(*this);
}

int FactorLevel::findColumn(const std::string& name) const {
    for (size_t i = 0; i < columns.size(); i++) {
        if (columns[i].name == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

FactorizedChunk FactorizedChunk::fromFlat(Chunk chunk) {
    auto level = std::make_shared<FactorLevel>();
    level->rows = chunk.numRows();
    auto columns = chunk.table->release();
    for (size_t i = 0; i < columns.size(); i++) {
        level->columns.push_back({chunk.names[i], chunk.types[i], shareColumn(std::move(columns[i]))});
    }
    FactorizedChunk out;
    out.levels_.push_back(std::move(level));
    return out;
}

bool FactorizedChunk::hasMultiplicity() const {
    return std::any_of(levels_.begin(), levels_.end(),
        [](const FactorLevelPtr& l) { return l->multiplicity != nullptr; });
}

int64_t FactorizedChunk::numTuples() const {
    if (levels_.empty()) {
        return 0;
    }
    if (!hasMultiplicity() || !last().isFilled()) {
        return rows();
    }
    auto weights = const_cast<FactorizedChunk*>(this)->weightsAtLast();
    return gpu::countTotal(weights->view()).value_or(std::numeric_limits<int64_t>::max()); // KERN-A1: saturates
}

std::optional<int64_t> FactorizedChunk::numTuplesOr(gpu::DeferredTotal& total) const {
    if (levels_.empty()) {
        return 0;
    }
    if (!hasMultiplicity() || !last().isFilled()) {
        return rows();
    }
    total.add(const_cast<FactorizedChunk*>(this)->weightsAtLast()->view());
    return std::nullopt;
}

std::pair<int, int> FactorizedChunk::find(const std::string& name) const {
    for (int l = numLevels() - 1; l >= 0; l--) {
        int c = level(l).findColumn(name);
        if (c >= 0) {
            return {l, c};
        }
    }
    return {-1, -1};
}

int FactorizedChunk::deepestLevel(const std::set<std::string>& names) const {
    int deepest = -1;
    for (const auto& n : names) {
        deepest = std::max(deepest, find(n).first);
    }
    return deepest;
}

std::shared_ptr<cudf::column> FactorizedChunk::ancestorMap(int from, int to) {
    if (to < 0) {
        to = numLevels() - 1;
    }
    if (from == to) {
        return nullptr;
    }
    level(to).ensureFilled();
    std::shared_ptr<cudf::column> map = level(to).parent;
    for (int l = to - 1; l > from; l--) {
        level(l).ensureFilled();
        map = shareColumn(gatherColumn(level(l).parent->view(), map->view()));
    }
    return map;
}

std::shared_ptr<cudf::column> FactorizedChunk::columnAtLast(const std::string& name) {
    auto [l, c] = find(name);
    if (l < 0) {
        throw InternalException("factorized chunk has no column " + name);
    }
    const int to = numLevels() - 1;
    level(l).ensureFilled();
    if (l == to) {
        return level(l).columns[static_cast<size_t>(c)].data;
    }
    auto map = ancestorMap(l, to);
    return shareColumn(gatherColumn(level(l).columns[static_cast<size_t>(c)].data->view(), map->view()));
}

MaterializedColumns FactorizedChunk::materialize(const Schema& schema, const std::set<std::string>* needed,
    int at, std::optional<std::pair<cudf::size_type, cudf::size_type>> slice) {
    if (at < 0) {
        at = numLevels() - 1;
    }
    MaterializedColumns out;
    out.rows = slice ? slice->second - slice->first : level(at).rows;
    // Maps from each ancestor level to the rows asked for, computed once per level.
    std::vector<std::shared_ptr<cudf::column>> maps(static_cast<size_t>(at + 1));
    auto mapFrom = [&](int l) -> std::shared_ptr<cudf::column> {
        auto& m = maps[static_cast<size_t>(l)];
        if (!m) {
            m = ancestorMap(l, at);
            if (slice) {
                auto part = cudf::slice(m->view(), {slice->first, slice->second})[0];
                m = shareColumn(std::make_unique<cudf::column>(part, gpu::stream()));
            }
        }
        return m;
    };
    out.views.reserve(schema.size());
    for (size_t i = 0; i < schema.size(); i++) {
        const auto& name = schema.names[i];
        if (needed && !needed->count(name)) {
            out.views.push_back(placeholder(out.rows));
            continue;
        }
        auto [l, c] = find(name);
        if (l < 0 || l > at) {
            throw InternalException("factorized chunk: column " + name + " is not available at level " +
                                    std::to_string(at));
        }
        level(l).ensureFilled();
        const auto& data = level(l).columns[static_cast<size_t>(c)].data;
        if (l == at) {
            out.shared.push_back(data);
            out.views.push_back(slice ? cudf::slice(data->view(), {slice->first, slice->second})[0]
                                      : data->view());
        } else {
            auto map = mapFrom(l);
            out.owned.push_back(gatherColumn(data->view(), map->view()));
            out.views.push_back(out.owned.back()->view());
        }
    }
    return out;
}

std::shared_ptr<cudf::column> FactorizedChunk::weightsAt(int at) {
    std::shared_ptr<cudf::column> weights;
    for (int l = 0; l <= at; l++) {
        const auto& m = level(l).multiplicity;
        if (!m) {
            continue;
        }
        if (l == at) {
            if (!weights) {
                weights = m;
            } else {
                weights = shareColumn(gpu::saturatingProduct(weights->view(), m->view()));
            }
            continue;
        }
        auto map = ancestorMap(l, at);
        auto here = gatherColumn(m->view(), map->view());
        weights = weights ? shareColumn(gpu::saturatingProduct(weights->view(), here->view()))
                          : shareColumn(std::move(here));
    }
    return weights;
}

std::shared_ptr<cudf::column> FactorizedChunk::weightsAtLast() {
    if (!hasMultiplicity()) {
        return nullptr;
    }
    // Propagated level by level so that intermediate products are not recomputed per level.
    std::shared_ptr<cudf::column> weights;
    for (int l = 0; l < numLevels(); l++) {
        auto& lev = level(l);
        if (l > 0 && weights) {
            lev.ensureFilled();
            weights = shareColumn(gatherColumn(weights->view(), lev.parent->view()));
        }
        if (lev.multiplicity) {
            weights = weights ? shareColumn(gpu::saturatingProduct(weights->view(), lev.multiplicity->view()))
                              : lev.multiplicity;
        }
    }
    return weights;
}

std::unique_ptr<cudf::column> selectedRows(const cudf::column_view& mask) {
    if (mask.type().id() != cudf::type_id::BOOL8) {
        throw InternalException("selectedRows of a mask that is not BOOL8");
    }
    const auto n = mask.size();
    rmm::device_uvector<int32_t> kept(static_cast<size_t>(n), gpu::stream(), gpu::memoryResource());
    const auto* values = mask.data<uint8_t>();
    const auto* nulls = mask.nullable() ? mask.null_mask() : nullptr;
    const auto offset = mask.offset();
    auto first = thrust::make_counting_iterator<int32_t>(0);
    auto end = thrust::copy_if(rmm::exec_policy_nosync(gpu::stream(), gpu::memoryResource()), first, first + n, kept.begin(),
        [=] __device__(int32_t i) -> bool {
            return values[i] != 0 && (nulls == nullptr || cudf::bit_is_set(nulls, i + offset));
        });
    kept.resize(static_cast<size_t>(end - kept.begin()), gpu::stream());
    const auto rows = static_cast<cudf::size_type>(kept.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, rows, kept.release(),
        rmm::device_buffer{}, 0);
}

void FactorizedChunk::applyMask(const cudf::column_view& mask, const Schema& schema) {
    const auto before = rows();
    auto selection = shareColumn(selectedRows(mask));
    const auto kept = selection->size();
    if (kept == before) {
        return;
    }
    auto& lastLevel = last();
    lastLevel.ensureFilled();
    // Few survivors: copying them is cheap and frees the rows that dropped out (guide OP-05).
    constexpr int COMPACT_BELOW = 8;
    if (static_cast<int64_t>(kept) * COMPACT_BELOW < before || numLevels() == 1 && kept * 2 < before) {
        auto level = std::make_shared<FactorLevel>();
        level->rows = kept;
        auto weights = weightsAtLast();
        std::vector<std::shared_ptr<cudf::column>> maps(static_cast<size_t>(numLevels()));
        for (int l = numLevels() - 1; l >= 0; l--) {
            auto& from = this->level(l);
            for (auto& c : from.columns) {
                // Only columns the schema still names are kept.
                if (!schema.contains(c.name)) {
                    continue;
                }
                auto& map = maps[static_cast<size_t>(l)];
                if (!map) {
                    auto up = ancestorMap(l);
                    map = up ? shareColumn(gatherColumn(up->view(), selection->view())) : selection;
                }
                level->columns.push_back({c.name, c.type, shareColumn(gatherColumn(c.data->view(), map->view()))});
            }
        }
        if (weights) {
            level->multiplicity = shareColumn(gatherColumn(weights->view(), selection->view()));
        }
        levels_.clear();
        levels_.push_back(std::move(level));
        return;
    }
    if (numLevels() > 1 && lastLevel.columns.empty() && !lastLevel.multiplicity) {
        // Already a selection: compose.
        lastLevel.parent = shareColumn(gatherColumn(lastLevel.parent->view(), selection->view()));
        lastLevel.rows = kept;
        return;
    }
    auto level = std::make_shared<FactorLevel>();
    level->rows = kept;
    level->parent = std::move(selection);
    levels_.push_back(std::move(level));
}

Chunk FactorizedChunk::flatten(const Schema& schema) {
    std::vector<std::unique_ptr<cudf::column>> out(schema.size());
    const int lastLevel = numLevels() - 1;
    std::vector<std::shared_ptr<cudf::column>> maps(static_cast<size_t>(numLevels()));
    level(lastLevel).ensureFilled();
    // How many schema columns read each stored column: the last reader can take a column of the
    // last level, which nothing else holds, instead of copying it.
    for (size_t i = 0; i < schema.size(); i++) {
        auto [l, c] = find(schema.names[i]);
        if (l < 0) {
            throw InternalException("factorized chunk has no column " + schema.names[i]);
        }
        level(l).ensureFilled();
        auto& data = level(l).columns[static_cast<size_t>(c)].data;
        if (l == lastLevel) {
            bool laterUse = false;
            for (size_t j = i + 1; j < schema.size(); j++) {
                auto [l2, c2] = find(schema.names[j]);
                laterUse |= l2 == lastLevel && level(l2).columns[static_cast<size_t>(c2)].data == data;
            }
            if (!laterUse && data.use_count() == 1) {
                out[i] = std::make_unique<cudf::column>(std::move(*data));
            } else {
                out[i] = std::make_unique<cudf::column>(data->view(), gpu::stream());
            }
            continue;
        }
        auto& map = maps[static_cast<size_t>(l)];
        if (!map) {
            map = ancestorMap(l);
        }
        out[i] = gatherColumn(data->view(), map->view());
    }
    auto table = std::make_unique<cudf::table>(std::move(out));
    if (table->num_columns() == 0) {
        throw InternalException("flatten of a chunk without columns");
    }
    Chunk chunk;
    chunk.table = std::move(table);
    chunk.names = schema.names;
    chunk.types = schema.types;
    return chunk;
}

void FlattenCursor::reset() {
    current_.reset();
    weights_.reset();
    scan_.clear();
    position_ = total_ = maxRows_ = 0;
    row_ = 0;
}

void FlattenCursor::set(FactorizedChunk chunk, int64_t maxRows) {
    maxRows_ = std::clamp<int64_t>(maxRows, 1, std::numeric_limits<cudf::size_type>::max());
    auto weights = chunk.weightsAtLast();
    current_ = chunk.flatten(schema_);
    weights_.reset();
    position_ = total_ = 0;
    row_ = 0;
    if (!weights) {
        return;
    }
    // Most chunks fit in one piece and many are all ones: one kernel and one wait decide that.
    // KERN-A1: next() scans the weights in INT64. A weight of INT64_MAX (a count that saturated) or
    // a total past INT64 would wrap the scan: an error, as in the aggregates.
    const auto [sum, largest] = gpu::int64Stats(weights->view());
    if (largest == std::numeric_limits<int64_t>::max() ||
        (weights->size() > 0 && largest > std::numeric_limits<int64_t>::max() / weights->size() &&
            !gpu::countTotal(weights->view()))) {
        throw OverflowException("The count of paths does not fit in INT64.");
    }
    // With the largest weight within a piece the sum cannot have wrapped (at most 2^31 rows).
    const bool withinPiece = largest >= 0 && largest <= maxRows_ && sum >= 0 && sum <= maxRows_;
    if (withinPiece && largest == 1 && sum == weights->size()) {
        return; // every row is one tuple
    }
    if (withinPiece) {
        current_->table = cudf::repeat(current_->table->view(), weights->view(), gpu::stream());
        return;
    }
    // A view of a column other levels may hold: copy before it is released.
    weights_ = std::make_unique<cudf::column>(weights->view(), gpu::stream());
}

std::optional<Chunk> FlattenCursor::next() {
    if (!current_) {
        return std::nullopt;
    }
    if (!weights_) {
        auto out = std::move(current_);
        current_.reset();
        return out;
    }
    // Rows [row_, end) together stand for at most maxRows_ tuples; a single heavier row is emitted
    // over several calls.
    const auto n = weights_->size();
    const auto* w = weights_->view().data<int64_t>();
    rmm::device_uvector<int64_t> scan(static_cast<size_t>(n - row_), gpu::stream());
    thrust::inclusive_scan(rmm::exec_policy(gpu::stream(), gpu::memoryResource()), w + row_, w + n, scan.begin());
    auto limit = position_ + maxRows_;
    auto it = thrust::upper_bound(rmm::exec_policy(gpu::stream(), gpu::memoryResource()), scan.begin(), scan.end(), limit);
    auto count = static_cast<cudf::size_type>(it - scan.begin());
    Chunk piece;
    piece.names = current_->names;
    piece.types = current_->types;
    if (count == 0 || position_ > 0) {
        // One row with more tuples than a piece.
        auto one = cudf::slice(current_->table->view(), {row_, row_ + 1})[0];
        const auto rowWeight = scan.element(0, gpu::stream());
        const auto emit = std::min(rowWeight - position_, maxRows_);
        piece.table = cudf::repeat(one, static_cast<cudf::size_type>(emit), gpu::stream());
        position_ += emit;
        if (position_ == rowWeight) {
            row_++;
            position_ = 0;
        }
    } else {
        auto rows = cudf::slice(current_->table->view(), {row_, row_ + count})[0];
        auto counts = cudf::slice(weights_->view(), {row_, row_ + count})[0];
        piece.table = cudf::repeat(rows, counts, gpu::stream());
        row_ += count;
        position_ = 0;
    }
    if (row_ >= n) {
        current_.reset();
        weights_.reset();
    }
    return piece;
}

size_t factorizedBytes(const FactorizedChunk& chunk) {
    size_t bytes = 0;
    std::set<const cudf::column*> seen;
    auto add = [&](const std::shared_ptr<cudf::column>& c) {
        if (c && seen.insert(c.get()).second) {
            bytes += c->alloc_size();
        }
    };
    for (int l = 0; l < chunk.numLevels(); l++) {
        const auto& lev = chunk.level(l);
        add(lev.parent);
        add(lev.multiplicity);
        for (const auto& c : lev.columns) {
            add(c.data);
        }
    }
    return bytes;
}

} // namespace creekdb::processor
