#include "processor/operator/hash_join.h"

#include <cudf/sorting.hpp>

#include <algorithm>
#include <limits>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/transform.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

const char* joinTypeName(JoinType type) {
    switch (type) {
    case JoinType::INNER: return "INNER";
    case JoinType::LEFT: return "LEFT";
    case JoinType::SEMI: return "SEMI";
    case JoinType::ANTI: return "ANTI";
    case JoinType::MARK: return "MARK";
    }
    return "?";
}

namespace {

std::vector<int> indicesOf(const Schema& schema, const std::vector<std::string>& names) {
    std::vector<int> idx;
    for (const auto& n : names) {
        idx.push_back(schema.require(n));
    }
    return idx;
}

Schema joinSchema(JoinType type, const Schema& probe, const Schema& build,
    const std::vector<std::string>& buildOutput, const std::string& markName) {
    Schema s = probe;
    switch (type) {
    case JoinType::INNER:
    case JoinType::LEFT:
        for (const auto& n : buildOutput) {
            s.add(n, build.types[build.require(n)]);
        }
        break;
    case JoinType::MARK: s.add(markName, TypeID::BOOL); break;
    default: break;
    }
    return s;
}

std::unique_ptr<cudf::column> indexColumn(rmm::device_uvector<cudf::size_type>&& v) {
    return std::make_unique<cudf::column>(std::move(v), rmm::device_buffer{}, 0);
}

// The keys of an inner join are the query's own `a = b`, where NaN equals nothing; cudf's join calls
// two NaNs equal. As NULLs they match nothing. `owned` keeps the new columns.
cudf::table_view withoutNans(const cudf::table_view& keys, std::vector<std::unique_ptr<cudf::column>>& owned) {
    std::vector<cudf::column_view> views;
    for (const auto& c : keys) {
        if (c.type().id() == cudf::type_id::FLOAT32 || c.type().id() == cudf::type_id::FLOAT64) {
            owned.push_back(cudf::column_nans_to_nulls(c, gpu::stream()));
            views.push_back(owned.back()->view());
        } else {
            views.push_back(c);
        }
    }
    return cudf::table_view(views);
}

} // namespace

HashJoin::HashJoin(JoinType type, OperatorPtr probe, OperatorPtr build,
    std::vector<std::string> probeKeys, std::vector<std::string> buildKeys,
    std::vector<std::string> buildOutput, std::string markName)
    : PhysicalOperator(children(std::move(probe), std::move(build))), type_(type),
      probeKeys_(std::move(probeKeys)), buildKeys_(std::move(buildKeys)),
      buildOutput_(std::move(buildOutput)) {
    schema_ = joinSchema(type, child(0).schema(), child(1).schema(), buildOutput_, markName);
    if (probeKeys_.size() != buildKeys_.size() || probeKeys_.empty()) {
        throw InternalException("hash join needs the same nonzero number of keys on both sides");
    }
    probeKeyIdx_ = indicesOf(child(0).schema(), probeKeys_);
    buildKeyIdx_ = indicesOf(child(1).schema(), buildKeys_);
    buildOutputIdx_ = indicesOf(child(1).schema(), buildOutput_);
}

HashJoin::~HashJoin() = default;

std::string HashJoin::details() const {
    std::string s = joinTypeName(type_);
    s += " ";
    for (size_t i = 0; i < probeKeys_.size(); i++) {
        s += (i ? " AND " : "") + probeKeys_[i] + " = " + buildKeys_[i];
    }
    if (spilledCount_ > 0) {
        s += " (spilled to " + std::to_string(spilledCount_) + " host partitions)";
    } else if (plannedPartitions_ > 0) {
        s += " (spill planned: " + std::to_string(plannedPartitions_) + " host partitions)";
    }
    return s;
}

bool HashJoin::acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) {
    if ((type_ != JoinType::INNER && type_ != JoinType::SEMI) || !child(0).schema().contains(column)) {
        return false;
    }
    return child(0).acceptSemiMask(column, mask);
}

int HashJoin::spilledPartitions() const {
    return spilledCount_;
}

void HashJoin::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    deterministic_ = ctx.deterministic;
    current_.reset();
    currentPos_ = 0;
    spilledBuild_.reset();
    spilledProbe_.reset();
    partition_ = -1;
    probeSpilled_ = false;
    spilledCount_ = 0;
    // Drain the build side; past the budget, switch to hash partitions in host memory.
    const size_t budget = operatorBudget(ctx);
    std::vector<Chunk> chunks;
    size_t bytes = 0;
    if (plannedPartitions_ > 0) {
        spilledBuild_ = std::make_unique<SpillPartitions>(plannedPartitions_);
        spilledCount_ = plannedPartitions_;
    }
    while (auto c = child(1).next(ctx)) {
        // The table holds the rows, and the hash table about 16 bytes for each: on integer keys, twice
        // what the rows take.
        bytes += c->table->alloc_size() + 16 * static_cast<size_t>(c->numRows());
        chunks.push_back(std::move(*c));
        if (bytes > budget && !spilledBuild_) {
            int partitions = static_cast<int>(std::min<size_t>(256, std::max<size_t>(8, 4 * bytes / std::max<size_t>(budget, 1))));
            spilledBuild_ = std::make_unique<SpillPartitions>(partitions);
            spilledCount_ = partitions;
        }
        if (spilledBuild_) {
            for (auto& x : chunks) {
                spilledBuild_->addHashed(x.table->view(),
                    std::vector<cudf::size_type>(buildKeyIdx_.begin(), buildKeyIdx_.end()));
            }
            chunks.clear();
        }
    }
    if (spilledBuild_) {
        return; // joined partition by partition in next()
    }
    build_ = concatChunks(chunks, child(1).schema());
    buildHashTable();
    gpu::stream().sync(); // EE-20: this pipeline's sink is done
}

void HashJoin::buildHashTable() {
    hashJoin_.reset();
    filteredJoin_.reset();
    buildKeyColumns_.clear();
    if (build_.numRows() == 0) {
        return;
    }
    auto keys = build_.table->view().select(buildKeyIdx_);
    if (type_ == JoinType::INNER) {
        keys = withoutNans(keys, buildKeyColumns_);
    }
    const auto nulls = nullKeysMatch_ ? cudf::null_equality::EQUAL : cudf::null_equality::UNEQUAL;
    if (type_ == JoinType::INNER || type_ == JoinType::LEFT) {
        hashJoin_ = std::make_unique<cudf::hash_join>(keys, nulls, gpu::stream());
    } else {
        filteredJoin_ = std::make_unique<cudf::filtered_join>(keys, nulls, gpu::stream());
    }
}

void HashJoin::closeImpl() {
    current_.reset();
    hashJoin_.reset();
    filteredJoin_.reset();
    buildKeyColumns_.clear();
    build_ = Chunk{};
    spilledBuild_.reset();
    spilledProbe_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> HashJoin::nextImpl(ExecContext& ctx) {
    if (current_) {
        return joinPiece(ctx);
    }
    if (!spilledBuild_) {
        auto probe = child(0).next(ctx);
        if (!probe) {
            return std::nullopt;
        }
        return joinProbe(std::move(*probe), ctx);
    }
    if (!probeSpilled_) {
        // Partition the probe side the same way (equal keys meet in the same partition).
        spilledProbe_ = std::make_unique<SpillPartitions>(spilledBuild_->size());
        while (auto c = child(0).next(ctx)) {
            spilledProbe_->addHashed(c->table->view(),
                std::vector<cudf::size_type>(probeKeyIdx_.begin(), probeKeyIdx_.end()));
        }
        probeSpilled_ = true;
    }
    auto buildLike = makeEmptyChunk(child(1).schema());
    auto probeLike = makeEmptyChunk(child(0).schema());
    while (++partition_ < spilledBuild_->size()) {
        ctx.checkInterrupt();
        auto probeTable = spilledProbe_->load(partition_, probeLike.table->view());
        if (probeTable->num_rows() == 0) {
            continue;
        }
        build_ = makeChunk(spilledBuild_->load(partition_, buildLike.table->view()), child(1).schema());
        buildHashTable();
        auto out = joinProbe(makeChunk(std::move(probeTable), child(0).schema()), ctx);
        // An empty first piece (a probe prefix with no partner here) does not end the partition:
        // while current_ holds more slices, hand it back and let next() re-enter, as the unspilled
        // path does.
        if (out && (out->numRows() > 0 || current_)) {
            return out;
        }
    }
    return std::nullopt;
}

std::optional<Chunk> HashJoin::joinProbe(Chunk probe, ExecContext& ctx) {
    if ((type_ == JoinType::INNER || type_ == JoinType::LEFT) && build_.numRows() > 0) {
        current_ = std::move(probe);
        currentPos_ = 0;
        pieceRows_ = current_->numRows();
        return joinPiece(ctx);
    }
    return joinChunk(std::move(probe));
}

// EE-30: the sizes of the two sides say little about a join on a key that is not unique: small
// inputs can match into more rows than fit in device memory. The size of the output is known before
// it is allocated, so the probe rows go a slice at a time, each giving at most the operator's
// budget. One probe row is the smallest piece: its output is about the size of the build side.
std::optional<Chunk> HashJoin::joinPiece(ExecContext& ctx) {
    const auto whole = current_->table->view();
    const auto total = whole.num_rows();
    const auto perRow = [](const cudf::table& table) {
        return static_cast<double>(table.alloc_size()) / std::max(1, table.num_rows());
    };
    const double rowBytes = std::max(1.0, perRow(*current_->table) + perRow(*build_.table));
    // Never below the morsel size, nor above what a column can hold.
    const double limit = std::min<double>(std::numeric_limits<cudf::size_type>::max(),
        std::max(static_cast<double>(ctx.chunkRows), static_cast<double>(operatorBudget(ctx)) / rowBytes));
    const bool inner = type_ == JoinType::INNER;
    // Starts from the last piece's size: counting all that is left for every piece costs as much as
    // the joins themselves.
    auto count = std::min(total - currentPos_, pieceRows_);
    while (true) {
        const auto slice = cudf::slice(whole, {currentPos_, currentPos_ + count})[0];
        std::vector<std::unique_ptr<cudf::column>> keyColumns;
        const auto keys = inner ? withoutNans(slice.select(probeKeyIdx_), keyColumns) : slice.select(probeKeyIdx_);
        const size_t size = inner ? hashJoin_->inner_join_size(keys, gpu::stream())
                                  : hashJoin_->left_join_size(keys, gpu::stream());
        if (static_cast<double>(size) > limit && count > 1) {
            // Matches are rarely even: this may take a few rounds.
            count = std::max(cudf::size_type{1},
                std::min(count / 2, static_cast<cudf::size_type>(count * (limit / static_cast<double>(size)))));
            continue;
        }
        try {
            auto [probeIdx, buildIdx] = inner ? hashJoin_->inner_join(keys, size, gpu::stream())
                                              : hashJoin_->left_join(keys, size, gpu::stream());
            auto probeMap = indexColumn(std::move(*probeIdx));
            auto buildMap = indexColumn(std::move(*buildIdx));
            if (deterministic_) {
                // CFG-35: the hash table's probe order depends on its insertion races.
                auto maps = cudf::table_view({probeMap->view(), buildMap->view()});
                auto sorted = cudf::sort(maps, {}, {cudf::null_order::AFTER, cudf::null_order::AFTER}, gpu::stream());
                auto columns = sorted->release();
                probeMap = std::move(columns[0]);
                buildMap = std::move(columns[1]);
            }
            auto left = gatherTable(slice, probeMap->view());
            auto right = gatherTable(build_.table->view().select(buildOutputIdx_), buildMap->view(), !inner);
            auto columns = left->release();
            for (auto& c : right->release()) {
                columns.push_back(std::move(c));
            }
            currentPos_ += count;
            pieceRows_ = static_cast<double>(size) * 2 <= limit && count <= std::numeric_limits<cudf::size_type>::max() / 2
                             ? count * 2
                             : count;
            if (currentPos_ >= total) {
                current_.reset();
            }
            return output(std::make_unique<cudf::table>(std::move(columns)));
        } catch (const std::bad_alloc&) {
            // Other operators hold more than the budget assumed.
            if (count <= 1) {
                throw;
            }
            count /= 2;
        }
    }
}

std::optional<Chunk> HashJoin::joinChunk(Chunk probeChunk) {
    auto* probe = &probeChunk;
    const auto n = probe->numRows();
    auto probeView = probe->table->view();
    auto probeKeys = probeView.select(probeKeyIdx_);
    std::vector<std::unique_ptr<cudf::column>> probeKeyColumns;
    if (type_ == JoinType::INNER) {
        probeKeys = withoutNans(probeKeys, probeKeyColumns);
    }
    const bool emptyBuild = build_.numRows() == 0;
    switch (type_) {
    case JoinType::INNER:
    case JoinType::LEFT: {
        if (type_ == JoinType::INNER) {
            return Chunk{};
        }
        // All-NULL build columns: gathering row 0 of the empty build table gives NULLs.
        cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
        auto map = cudf::make_column_from_scalar(zero, n, gpu::stream());
        auto nulls = gatherTable(build_.table->view().select(buildOutputIdx_), map->view(), true);
        auto columns = probe->table->release();
        for (auto& c : nulls->release()) {
            columns.push_back(std::move(c));
        }
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
    case JoinType::SEMI:
    case JoinType::ANTI: {
        if (emptyBuild) {
            if (type_ == JoinType::SEMI) {
                return Chunk{};
            }
            return output(std::move(probe->table));
        }
        auto idx = type_ == JoinType::SEMI ? filteredJoin_->semi_join(probeKeys, gpu::stream())
                                           : filteredJoin_->anti_join(probeKeys, gpu::stream());
        auto map = indexColumn(std::move(*idx));
        if (deterministic_) {
            auto sorted = cudf::sort(cudf::table_view({map->view()}), {}, {}, gpu::stream());
            map = std::move(sorted->release()[0]);
        }
        return output(gatherTable(probeView, map->view()));
    }
    case JoinType::MARK: {
        auto mark = boolColumn(false, n);
        if (!emptyBuild) {
            auto idx = filteredJoin_->semi_join(probeKeys, gpu::stream());
            auto map = indexColumn(std::move(*idx));
            cudf::numeric_scalar<bool> yes(true, true, gpu::stream());
            std::vector<std::reference_wrapper<const cudf::scalar>> source{yes};
            auto scattered = cudf::scatter(source, map->view(), cudf::table_view({mark->view()}),
                gpu::stream());
            mark = std::move(scattered->release()[0]);
        }
        auto columns = probe->table->release();
        columns.push_back(std::move(mark));
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
    }
    return std::nullopt;
}

// ---- CrossProduct ----------------------------------------------------------------------------

static Schema crossSchema(const Schema& l, const Schema& r) {
    Schema s = l;
    for (size_t i = 0; i < r.size(); i++) {
        s.add(r.names[i], r.types[i]);
    }
    return s;
}

CrossProduct::CrossProduct(OperatorPtr left, OperatorPtr right, bool outer)
    : PhysicalOperator(children(std::move(left), std::move(right))), outer_(outer) {
    schema_ = crossSchema(child(0).schema(), child(1).schema());
}

void CrossProduct::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    right_ = std::make_shared<const Chunk>(drainChild(1, ctx));
    gpu::stream().sync(); // EE-20: this pipeline's sink is done
    left_.reset();
    factorizedLeft_.reset();
    leftPos_ = 0;
}

void CrossProduct::closeImpl() {
    right_.reset();
    left_.reset();
    factorizedLeft_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> CrossProduct::nextImpl(ExecContext& ctx) {
    const auto rightRows = right_->numRows();
    if (rightRows == 0) {
        if (!outer_) {
            return std::nullopt;
        }
        auto left = child(0).next(ctx);
        if (!left) {
            return std::nullopt;
        }
        const auto n = left->numRows();
        cudf::numeric_scalar<int32_t> zero(0, true, gpu::stream());
        auto map = cudf::make_column_from_scalar(zero, n, gpu::stream());
        auto nulls = gatherTable(right_->table->view(), map->view(), true);
        auto columns = left->table->release();
        for (auto& c : nulls->release()) {
            columns.push_back(std::move(c));
        }
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
    if (!left_ || leftPos_ >= left_->numRows()) {
        left_ = child(0).next(ctx);
        leftPos_ = 0;
        if (!left_) {
            return std::nullopt;
        }
    }
    auto perSlice = static_cast<cudf::size_type>(
        std::max<int64_t>(1, ctx.chunkRows / std::max<int64_t>(1, rightRows)));
    auto end = std::min(left_->numRows(), leftPos_ + perSlice);
    auto leftView = cudf::slice(left_->table->view(), {leftPos_, end})[0];
    leftPos_ = end;
    return output(cudf::cross_join(leftView, right_->table->view(), gpu::stream()));
}

namespace {

// Rows of one piece of a cross product: left rows [begin, begin + count), each with every right row.
class CrossLevel final : public LazyLevel {
public:
    CrossLevel(std::shared_ptr<const Chunk> right, cudf::size_type begin, cudf::size_type count)
        : right_(std::move(right)), begin_(begin), count_(count) {}

    void fill(FactorLevel& level) const override {
        const cudf::data_type i32{cudf::type_id::INT32};
        const auto m = right_->numRows();
        cudf::numeric_scalar<int32_t> start(0, true, gpu::stream());
        auto position = cudf::sequence(level.rows, start, gpu::stream());
        cudf::numeric_scalar<int32_t> perLeft(m, true, gpu::stream());
        auto leftRow = cudf::binary_operation(position->view(), perLeft, cudf::binary_operator::DIV, i32, gpu::stream());
        cudf::numeric_scalar<int32_t> first(begin_, true, gpu::stream());
        level.parent = std::shared_ptr<cudf::column>(cudf::binary_operation(leftRow->view(), first,
            cudf::binary_operator::ADD, i32, gpu::stream()));
        auto rightRow = cudf::binary_operation(position->view(), perLeft, cudf::binary_operator::MOD, i32, gpu::stream());
        // Only the columns still wanted.
        std::vector<cudf::size_type> wanted;
        for (const auto& c : level.columns) {
            if (c.lazySlot >= 0) {
                wanted.push_back(c.lazySlot);
            }
        }
        std::sort(wanted.begin(), wanted.end());
        wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
        auto gathered = gatherTable(right_->table->view().select(wanted), rightRow->view())->release();
        std::vector<std::shared_ptr<cudf::column>> shared;
        for (auto& c : gathered) {
            shared.emplace_back(std::move(c));
        }
        for (auto& c : level.columns) {
            if (c.lazySlot >= 0) {
                auto at = std::lower_bound(wanted.begin(), wanted.end(), c.lazySlot) - wanted.begin();
                c.data = shared[static_cast<size_t>(at)];
                c.lazySlot = -1;
            }
        }
    }

    LevelSegments segments() const override {
        LevelSegments out;
        out.begin = begin_;
        out.end = begin_ + count_;
        out.counts = constantColumn(Value(static_cast<int64_t>(right_->numRows())), count_);
        return out;
    }

private:
    std::shared_ptr<const Chunk> right_;
    cudf::size_type begin_, count_;
};

} // namespace

std::optional<FactorizedChunk> CrossProduct::nextFactorizedImpl(ExecContext& ctx) {
    const auto rightRows = right_->numRows();
    if (rightRows == 0) {
        if (outer_) {
            return PhysicalOperator::nextFactorizedImpl(ctx); // flat rows with NULLs
        }
        return std::nullopt;
    }
    if (!factorizedLeft_ || leftPos_ >= factorizedLeft_->rows()) {
        factorizedLeft_ = pullFactorized(0, ctx);
        leftPos_ = 0;
        if (!factorizedLeft_) {
            return std::nullopt;
        }
        factorizedLeft_->last().ensureFilled();
    }
    auto perSlice = static_cast<cudf::size_type>(
        std::max<int64_t>(1, ctx.chunkRows / std::max<int64_t>(1, rightRows)));
    auto end = std::min(factorizedLeft_->rows(), leftPos_ + perSlice);
    auto count = end - leftPos_;
    if (static_cast<int64_t>(count) * rightRows > std::numeric_limits<cudf::size_type>::max()) {
        throw RuntimeException("cross product piece does not fit in one column");
    }
    auto level = std::make_shared<FactorLevel>();
    level->rows = count * rightRows;
    level->lazy = std::make_shared<CrossLevel>(right_, leftPos_, count);
    const auto& rightSchema = child(1).schema();
    for (size_t i = 0; i < rightSchema.size(); i++) {
        level->columns.push_back({rightSchema.names[i], rightSchema.types[i], nullptr, static_cast<int>(i)});
    }
    leftPos_ = end;
    FactorizedChunk out = *factorizedLeft_;
    out.addLevel(std::move(level));
    return out;
}

} // namespace creekdb::processor
