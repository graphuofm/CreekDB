#include "processor/physical_operator.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "common/log.h"
#include "common/issue_ledger.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

namespace {
// OP-32: under PROFILE the stream is synchronized around each call and a pair of CUDA events
// times the device's work.
class Timer {
public:
    Timer(ExecContext& ctx, OperatorStats& stats) : ctx_(ctx), stats_(stats) {
        start_ = std::chrono::steady_clock::now();
        if (ctx_.profile) {
            auto& counters = gpu::transferCounters();
            moved_ = counters.toDevice + counters.toHost;
            if (cudaEventCreate(&begin_) == cudaSuccess && cudaEventCreate(&end_) == cudaSuccess) {
                cudaEventRecord(begin_, gpu::stream().get());
            }
        }
    }
    ~Timer() {
        if (ctx_.profile) {
            if (end_) {
                cudaEventRecord(end_, gpu::stream().get());
            }
            gpu::stream().sync();
            float ms = 0;
            if (end_ && cudaEventElapsedTime(&ms, begin_, end_) == cudaSuccess) {
                stats_.deviceMs += ms;
            }
            if (begin_) {
                cudaEventDestroy(begin_);
            }
            if (end_) {
                cudaEventDestroy(end_);
            }
            auto& counters = gpu::transferCounters();
            stats_.bytesMoved += counters.toDevice + counters.toHost - moved_;
            stats_.memoryPeak = std::max(stats_.memoryPeak, gpu::memoryPeak());
        }
        stats_.inclusiveMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_)
                                  .count();
    }

private:
    ExecContext& ctx_;
    OperatorStats& stats_;
    std::chrono::steady_clock::time_point start_;
    cudaEvent_t begin_ = nullptr, end_ = nullptr;
    uint64_t moved_ = 0;
};
} // namespace

PhysicalOperator::PhysicalOperator(Schema schema,
    std::vector<std::unique_ptr<PhysicalOperator>> children, std::source_location loc)
    : schema_(std::move(schema)), children_(std::move(children)), location_(loc) {}

int PhysicalOperator::assignPipelines(int current, int next) {
    pipeline_ = current;
    if (auto* sub = printedSubplan()) {
        next = sub->assignPipelines(next, next + 1);
    }
    for (size_t i = 0; i < children_.size(); i++) {
        if (drainsChild(i)) {
            next = children_[i]->assignPipelines(next, next + 1);
        } else {
            next = children_[i]->assignPipelines(current, next);
        }
    }
    return next;
}

int PhysicalOperator::numberOperators(int first) {
    if (first == 0) {
        assignPipelines(0, 1);
    }
    id_ = first++;
    if (auto* sub = printedSubplan()) {
        first = sub->numberOperators(first);
    }
    for (auto& c : children_) {
        first = c->numberOperators(first);
    }
    return first;
}

void PhysicalOperator::checkCardinality(ExecContext& ctx) {
    if (finished_) {
        return;
    }
    finished_ = true;
    if (estimatedRows_ < 0 || !ledger::enabled()) {
        return;
    }
    // The counts it compares are still being summed on the device: check when they are read (GPU-B1).
    bool pending = pendingTuples_ && pendingTuples_->pending();
    for (const auto& c : children_) {
        pending = pending || (c->pendingTuples_ && c->pendingTuples_->pending());
    }
    if (pending) {
        cardinalityDeferred_ = true;
        deferredPlan_ = ctx.plan;
        return;
    }
    checkCardinalityNow(ctx.plan);
}

void PhysicalOperator::checkCardinalityNow(const PhysicalOperator* plan) {
    const double est = std::max(estimatedRows_, 1.0);
    const double act = std::max(static_cast<double>(stats_.rowsOut), 1.0);
    if (est / act <= 10 && act / est <= 10) {
        return;
    }
    // Below this a wrong estimate can't change much on a GPU; on tiny test tables it is only noise.
    constexpr double MIN_ROWS_THAT_MATTER = 10000;
    if (std::max(est, act) < MIN_ROWS_THAT_MATTER) {
        return;
    }
    // Report the error where it appears: not when an input is already off by >10x in the same
    // direction and this operator's ratio is within 2x of that input's.
    const double ratio = est / act;
    for (const auto& c : children_) {
        if (c->estimatedRows_ < 0) {
            continue;
        }
        const double cr = std::max(c->estimatedRows_, 1.0) / std::max(static_cast<double>(c->stats_.rowsOut), 1.0);
        bool sameDirection = (ratio > 10 && cr > 10) || (ratio < 0.1 && cr < 0.1);
        if (sameDirection && std::max(ratio / cr, cr / ratio) <= 2) {
            return;
        }
    }
    std::string file = location_.file_name();
    if (auto p = file.find("src/"); p != std::string::npos) {
        file = file.substr(p);
    }
    auto estimated = std::to_string(static_cast<int64_t>(estimatedRows_));
    auto actual = std::to_string(stats_.rowsOut);
    ledger::record({ledger::IssueKind::CARDINALITY_ERROR,
        name() + "#" + std::to_string(id_) + " (" + file + ":" + std::to_string(location_.line()) + ")",
        "estimated " + estimated + ", actual " + actual, "", "", "",
        {{"estimated", estimated}, {"actual", actual},
            {"plan", plan ? plan->printTree(false) : printTree(false)}}});
}

const OperatorStats& PhysicalOperator::stats() const {
    if (pendingTuples_ && pendingTuples_->pending()) {
        stats_.rowsOut += static_cast<uint64_t>(pendingTuples_->take());
    }
    return stats_;
}

bool PhysicalOperator::anyPending() const {
    if (cardinalityDeferred_ || (pendingTuples_ && pendingTuples_->pending())) {
        return true;
    }
    for (const auto& c : children_) {
        if (c->anyPending()) {
            return true;
        }
    }
    return false;
}

void PhysicalOperator::settleCounts() const {
    for (const auto& c : children_) {
        c->settleCounts();
    }
    stats();
}

void PhysicalOperator::runDeferredChecks() {
    for (auto& c : children_) {
        c->runDeferredChecks();
    }
    if (cardinalityDeferred_) {
        cardinalityDeferred_ = false;
        checkCardinalityNow(deferredPlan_);
    }
}

void PhysicalOperator::releaseCounters() {
    for (auto& c : children_) {
        c->releaseCounters();
    }
    pendingTuples_.reset();
}

void PhysicalOperator::settlePending() noexcept {
    if (!anyPending()) {
        return;
    }
    try {
        settleCounts(); // the first read waits; the others find nothing running
        runDeferredChecks();
        releaseCounters(); // after every read: a free in between would make the next read wait
    } catch (const std::exception& e) {
        // close() must not throw (a lost context, a failed statement): the counts are only statistics.
        CREEKDB_LOG(Warn, "processor", std::string("operator row counts were not read: ") + e.what());
    }
}

PhysicalOperator::~PhysicalOperator() = default;

void PhysicalOperator::open(ExecContext& ctx) {
    ctx.checkInterrupt();
    settlePending(); // what the last execution still owes (a pipeline copy opens once per morsel)
    pendingTuples_.reset();
    cardinalityDeferred_ = false;
    finished_ = false;
    stats_ = OperatorStats{};
    if (ctx.profile) {
        gpu::resetMemoryPeak();
    }
    Timer timer(ctx, stats_);
    openImpl(ctx);
}

std::optional<Chunk> PhysicalOperator::next(ExecContext& ctx) {
    Timer timer(ctx, stats_);
    while (true) {
        ctx.checkInterrupt();
        auto chunk = nextImpl(ctx);
        if (!chunk) {
            checkCardinality(ctx);
            if (ctx.operatorFinished && !finishedReported_) {
                finishedReported_ = true;
                ctx.operatorFinished();
            }
            return std::nullopt;
        }
        if (chunk->numRows() == 0) {
            continue;
        }
        if (chunk->numColumns() != static_cast<cudf::size_type>(schema_.size())) {
            throw InternalException(name() + " produced " + std::to_string(chunk->numColumns()) +
                                    " columns for schema " + schema_.toString());
        }
        if (chunk->names.empty()) {
            chunk->names = schema_.names;
            chunk->types = schema_.types;
        }
        stats_.rowsOut += chunk->numRows();
        stats_.chunksOut++;
        if (ctx.profile) {
            stats_.memoryAfter = gpu::memoryUsed();
        }
        if (ctx.chunkProduced) {
            ctx.chunkProduced(static_cast<uint64_t>(chunk->numRows()));
        }
        return chunk;
    }
}

std::optional<FactorizedChunk> PhysicalOperator::nextFactorized(ExecContext& ctx) {
    Timer timer(ctx, stats_);
    while (true) {
        ctx.checkInterrupt();
        auto chunk = nextFactorizedImpl(ctx);
        if (!chunk) {
            checkCardinality(ctx);
            if (ctx.operatorFinished && !finishedReported_) {
                finishedReported_ = true;
                ctx.operatorFinished();
            }
            return std::nullopt;
        }
        if (chunk->rows() == 0) {
            continue;
        }
        // With multiplicities the tuple count takes a kernel and a wait for the GPU, and only
        // PROFILE and the ledger's cardinality check read it.
        // GPU-B1: without PROFILE it is summed on the device and read when the operator closes.
        if (ctx.profile) {
            stats_.rowsOut += static_cast<uint64_t>(chunk->numTuples());
        } else if (!ledger::enabled()) {
            stats_.rowsOut += static_cast<uint64_t>(chunk->rows()); // nobody reads the tuple count
        } else {
            if (!pendingTuples_) {
                pendingTuples_ = std::make_unique<gpu::DeferredTotal>();
            }
            if (const auto known = chunk->numTuplesOr(*pendingTuples_)) {
                stats_.rowsOut += static_cast<uint64_t>(*known);
            }
        }
        stats_.chunksOut++;
        if (ctx.profile) {
            stats_.memoryAfter = gpu::memoryUsed();
        }
        if (ctx.chunkProduced) {
            ctx.chunkProduced(static_cast<uint64_t>(chunk->numTuples()));
        }
        return chunk;
    }
}

std::optional<FactorizedChunk> PhysicalOperator::nextFactorizedImpl(ExecContext& ctx) {
    auto chunk = nextImpl(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    if (chunk->numRows() == 0) {
        return FactorizedChunk{};
    }
    if (chunk->names.empty()) {
        chunk->names = schema_.names;
        chunk->types = schema_.types;
    }
    return FactorizedChunk::fromFlat(std::move(*chunk));
}

std::optional<FactorizedChunk> PhysicalOperator::pullFactorized(size_t i, ExecContext& ctx) {
    if (ctx.factorize) {
        return children_[i]->nextFactorized(ctx);
    }
    auto chunk = children_[i]->next(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    return FactorizedChunk::fromFlat(std::move(*chunk));
}

void PhysicalOperator::close() {
    settlePending();
    closeImpl();
}

void PhysicalOperator::resetForReuse() {
    finishedReported_ = false;
    resetShared();
    if (auto* sub = printedSubplan()) {
        sub->resetForReuse();
    }
    for (auto& c : children_) {
        c->resetForReuse();
    }
}

bool PhysicalOperator::containsWrites() const {
    for (const auto& c : children_) {
        if (c->containsWrites()) {
            return true;
        }
    }
    return false;
}

void PhysicalOperator::addStatsFrom(const PhysicalOperator& other) {
    const_cast<PhysicalOperator&>(other).settlePending(); // a pipeline copy: its own checks run here
    stats_.rowsOut += other.stats_.rowsOut;
    stats_.chunksOut += other.stats_.chunksOut;
    stats_.inclusiveMs += other.stats_.inclusiveMs;
    stats_.deviceMs += other.stats_.deviceMs;
    stats_.bytesMoved += other.stats_.bytesMoved;
    for (size_t i = 0; i < children_.size() && i < other.children_.size(); i++) {
        children_[i]->addStatsFrom(*other.children_[i]);
    }
}

std::unique_ptr<PhysicalOperator> PhysicalOperator::insertFlattens(std::unique_ptr<PhysicalOperator> root) {
    for (size_t i = 0; i < root->children_.size(); i++) {
        root->children_[i] = insertFlattens(std::move(root->children_[i]));
        // insertFlattens wrapped the child if it factorizes; a parent that reads factors takes the
        // factorizing child itself.
        auto& child = root->children_[i];
        if (dynamic_cast<Flatten*>(child.get()) && root->readsFactorized(i)) {
            child = std::move(child->children_[0]);
        }
    }
    if (root->factorizes()) {
        return std::make_unique<Flatten>(std::move(root));
    }
    return root;
}


Flatten::Flatten(std::unique_ptr<PhysicalOperator> child)
    : PhysicalOperator(children(std::move(child))), cursor_(schema_) {
    schema_ = this->child().schema();
}

void Flatten::openImpl(ExecContext& ctx) {
    cursor_.reset();
    PhysicalOperator::openImpl(ctx);
}

void Flatten::closeImpl() {
    cursor_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> Flatten::nextImpl(ExecContext& ctx) {
    if (!ctx.factorize) {
        return child().next(ctx);
    }
    while (true) {
        if (auto piece = cursor_.next()) {
            return piece;
        }
        auto chunk = child().nextFactorized(ctx);
        if (!chunk) {
            return std::nullopt;
        }
        cursor_.set(std::move(*chunk), ctx.chunkRows);
    }
}

void PhysicalOperator::openImpl(ExecContext& ctx) {
    for (auto& c : children_) {
        if (c->containsWrites()) {
            c->open(ctx);
        }
    }
    for (auto& c : children_) {
        if (!c->containsWrites()) {
            c->open(ctx);
        }
    }
}

void PhysicalOperator::closeImpl() {
    for (auto& c : children_) {
        c->close();
    }
}

Chunk PhysicalOperator::drainChild(size_t i, ExecContext& ctx) {
    std::vector<Chunk> chunks;
    while (auto c = children_[i]->next(ctx)) {
        chunks.push_back(std::move(*c));
    }
    return concatChunks(chunks, children_[i]->schema());
}

std::string PhysicalOperator::printTree(bool withStats) const {
    std::string out;
    printTree(out, 0, withStats);
    return out;
}

std::string PhysicalOperator::printLogical() const {
    std::string out;
    printLogical(out, 0);
    return out;
}

static const char* logicalNameOf(const std::string& physical) {
    static const std::pair<const char*, const char*> names[] = {
        {"ScanTable", "SCAN"}, {"PrimaryKeyLookup", "INDEX_SCAN"}, {"IndexLookup", "INDEX_SCAN"},
        {"Extend", "EXTEND"},
        {"RecursiveExtend", "RECURSIVE_EXTEND"}, {"Filter", "FILTER"}, {"Projection", "PROJECTION"},
        {"HashJoin", "HASH_JOIN"}, {"RangeJoin", "RANGE_JOIN"}, {"CrossProduct", "CROSS_PRODUCT"},
        {"HashAggregate", "AGGREGATE"}, {"Window", "WINDOW"}, {"OrderBy", "ORDER_BY"}, {"TopK", "TOP_K"}, {"Limit", "LIMIT"},
        {"Distinct", "DISTINCT"}, {"UnionAll", "UNION_ALL"}, {"SetOperation", "SET_OPERATION"}, {"Unwind", "UNWIND"},
        {"SharedScan", "ACCUMULATED_INPUT"}, {"TableFunctionCall", "TABLE_FUNCTION_CALL"},
        {"HostToDevice", "TABLE_FUNCTION_CALL"}, {"FileScan", "LOAD_FROM"}, {"CreateNodes", "INSERT_NODE"}, {"CreateRels", "INSERT_REL"},
        {"SetProperties", "SET_PROPERTY"}, {"Delete", "DELETE"}, {"MergeNodes", "MERGE_NODE"},
        {"MergeRels", "MERGE_REL"}, {"Sink", "SINK"}, {"TableSource", "PARAMETER_TABLE"},
        {"EmptyResult", "EMPTY_RESULT"}};
    for (const auto& [p, l] : names) {
        if (physical == p) {
            return l;
        }
    }
    return nullptr; // folded: GatherProperties, SingleRow
}

void PhysicalOperator::printLogical(std::string& out, int depth) const {
    const char* logical = logicalNameOf(name());
    int childDepth = depth;
    if (logical) {
        out += std::string(depth * 2, ' ') + logical;
        auto d = details();
        if (!d.empty()) {
            out += " [" + d + "]";
        }
        if (estimatedRows_ >= 0) {
            // PL-12: rows of this operator and everything below it.
            std::function<double(const PhysicalOperator&)> rowsBelow = [&](const PhysicalOperator& op) {
                double total = std::max(op.estimatedRows(), 0.0);
                if (const auto* sub2 = op.printedSubplan()) {
                    total += rowsBelow(*sub2);
                }
                for (size_t i = 0; i < op.numChildren(); i++) {
                    total += rowsBelow(op.child(i));
                }
                return total;
            };
            out += " est=" + std::to_string(static_cast<int64_t>(estimatedRows_)) +
                   " cost=" + std::to_string(static_cast<int64_t>(rowsBelow(*this)));
        }
        out += "\n";
        childDepth = depth + 1;
    }
    if (const auto* sub = printedSubplan()) {
        sub->printLogical(out, childDepth);
    }
    for (const auto& c : children_) {
        c->printLogical(out, childDepth);
    }
}

static std::string humanBytes(double bytes) {
    char buf[32];
    if (bytes < 1024) {
        std::snprintf(buf, sizeof(buf), "%.0fB", bytes);
    } else if (bytes < 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.1fKB", bytes / 1024);
    } else if (bytes < 1024.0 * 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.1fMB", bytes / (1024 * 1024));
    } else {
        std::snprintf(buf, sizeof(buf), "%.2fGB", bytes / (1024.0 * 1024 * 1024));
    }
    return buf;
}

void PhysicalOperator::printTree(std::string& out, int depth, bool withStats) const {
    out += std::string(depth * 2, ' ') + name();
    if (id_ >= 0) {
        out += "#" + std::to_string(id_);
    }
    auto d = details();
    if (!d.empty()) {
        out += " [" + d + "]";
    }
    out += std::string(" {") + device() + "}";
    if (estimatedRows_ >= 0) {
        out += " est=" + std::to_string(static_cast<int64_t>(estimatedRows_));
    }
    if (estimate_.bytes >= 0) {
        // PL-40: bytes the kernels move, kernel launches, bytes crossing into the device, time.
        char buf[120];
        std::snprintf(buf, sizeof(buf), " bytes=%s kernels=%.0f xfer=%s cost=%.3fms", humanBytes(estimate_.bytes).c_str(),
            estimate_.kernels, humanBytes(std::max(estimate_.transferBytes, 0.0)).c_str(), estimate_.ms);
        out += buf;
    }
    if (withStats) {
        double childMs = 0;
        uint64_t rowsIn = 0;
        for (const auto& c : children_) {
            childMs += c->stats().inclusiveMs;
            rowsIn += c->stats().rowsOut;
        }
        char buf[240];
        std::snprintf(buf, sizeof(buf),
            " in=%llu rows=%llu chunks=%llu time=%.3fms self=%.3fms gpu=%.3fms moved=%.1fMB mem=%.1fMB pipeline=%d peak=%.1fMB",
            static_cast<unsigned long long>(rowsIn), static_cast<unsigned long long>(stats_.rowsOut),
            static_cast<unsigned long long>(stats_.chunksOut), stats_.inclusiveMs,
            stats_.inclusiveMs - childMs, stats_.deviceMs, static_cast<double>(stats_.bytesMoved) / (1 << 20),
            static_cast<double>(stats_.memoryAfter) / (1 << 20), pipeline_, static_cast<double>(stats_.memoryPeak) / (1 << 20));
        out += buf;
    }
    out += "\n";
    if (const auto* sub = printedSubplan()) {
        sub->printTree(out, depth + 1, withStats);
    }
    for (const auto& c : children_) {
        c->printTree(out, depth + 1, withStats);
    }
}

} // namespace creekdb::processor
