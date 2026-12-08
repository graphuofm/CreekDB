#include "processor/operator/morsel_driver.h"

#include "common/gpu.h"
#include "common/thread_name.h"
#include "processor/admission.h"
#include "creekdb/exception.h"
#include "processor/graph_reader.h"
#include "processor/operator/extend.h"
#include "processor/operator/scan.h"

namespace creekdb::processor {

// What workers read through: storage is one transaction's, so its calls run one at a time; the
// stream is synchronized before the lock is released, since what a call cached for this thread's
// stream may be read by another thread's next.
class SerializedReader final : public GraphReader {
public:
    explicit SerializedReader(const GraphReader& base) : base_(base) {}

    const catalog::Catalog& catalog() const override { return base_.catalog(); }
    uint64_t numRows(table_id_t table) const override { return base_.numRows(table); }
    uint64_t numOffsets(table_id_t table) const override { return base_.numOffsets(table); }
    uint32_t numSegments(table_id_t table) const override { return base_.numSegments(table); }
    std::optional<SegmentColumns> segmentColumns(table_id_t table, uint32_t segment,
        const std::vector<property_id_t>& columns) const override { // temporal hook (TE-01)
        std::lock_guard lock(mutex_);
        auto c = base_.segmentColumns(table, segment, columns);
        gpu::stream().sync();
        return c;
    }
    Chunk readSegment(table_id_t table, uint32_t segment, const std::vector<property_id_t>& columns) const override {
        std::lock_guard lock(mutex_);
        auto chunk = base_.readSegment(table, segment, columns);
        gpu::stream().sync();
        return chunk;
    }
    Chunk gather(table_id_t table, const cudf::column_view& rows, const std::vector<property_id_t>& columns) const override {
        std::lock_guard lock(mutex_);
        auto chunk = base_.gather(table, rows, columns);
        gpu::stream().sync();
        return chunk;
    }
    std::unique_ptr<cudf::column> lookupPrimaryKey(table_id_t nodeTable, const cudf::column_view& keys) const override {
        std::lock_guard lock(mutex_);
        auto column = base_.lookupPrimaryKey(nodeTable, keys);
        gpu::stream().sync();
        return column;
    }
    std::shared_ptr<const graph::Topology> topology(table_id_t relConnection) const override {
        std::lock_guard lock(mutex_);
        auto topology = base_.topology(relConnection);
        gpu::stream().sync();
        return topology;
    }
    std::unique_ptr<cudf::table> lookupPrimaryKeyVersions(table_id_t nodeTable, const cudf::column_view& keys) const override {
        std::lock_guard lock(mutex_);
        auto table = base_.lookupPrimaryKeyVersions(nodeTable, keys);
        gpu::stream().sync();
        return table;
    }
    std::unique_ptr<cudf::table> lookupIndex(table_id_t table, const std::vector<property_id_t>& columns,
        const IndexRange& range) const override {
        std::lock_guard lock(mutex_);
        auto rows = base_.lookupIndex(table, columns, range);
        gpu::stream().sync();
        return rows;
    }
    std::shared_ptr<const temporal::ShortcutTable> temporalShortcuts(table_id_t relConnection) const override {
        std::lock_guard lock(mutex_);
        auto table = base_.temporalShortcuts(relConnection);
        gpu::stream().sync();
        return table;
    }
    std::shared_ptr<const graph::Topology> snapshotTopology(table_id_t relConnection, const Value& time) const override {
        std::lock_guard lock(mutex_);
        auto topology = base_.snapshotTopology(relConnection, time);
        gpu::stream().sync();
        return topology;
    }
    std::shared_ptr<const cudf::table> validTimesInCsrOrder(table_id_t relConnection, bool backward) const override {
        std::lock_guard lock(mutex_); // temporal hook (TE-01)
        auto table = base_.validTimesInCsrOrder(relConnection, backward);
        gpu::stream().sync();
        return table;
    }
    std::shared_ptr<const temporal::TemporalGraph> temporalGraph(table_id_t relConnection, property_id_t time,
        property_id_t weight) const override {
        std::lock_guard lock(mutex_);
        auto graph = base_.temporalGraph(relConnection, time, weight);
        gpu::stream().sync();
        return graph;
    }
    Chunk versionsBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from,
        std::optional<int64_t> to) const override {
        std::lock_guard lock(mutex_);
        auto chunk = base_.versionsBetween(table, columns, from, to);
        gpu::stream().sync();
        return chunk;
    }
    Chunk changesBetween(table_id_t table, const std::vector<property_id_t>& columns, int64_t from, int64_t to) const override {
        std::lock_guard lock(mutex_);
        auto chunk = base_.changesBetween(table, columns, from, to);
        gpu::stream().sync();
        return chunk;
    }
    std::shared_ptr<const void> tableVersion(table_id_t table) const override { return base_.tableVersion(table); }
    uint64_t tableVersionNumber(table_id_t table) const override { return base_.tableVersionNumber(table); }
    std::optional<RowChanges> changesSince(table_id_t table, uint64_t version) const override {
        return base_.changesSince(table, version);
    }
    std::optional<ColumnStatistics> columnStatistics(table_id_t table, property_id_t property) const override {
        std::lock_guard lock(mutex_);
        return base_.columnStatistics(table, property);
    }
    std::vector<uint32_t> segmentsMatching(table_id_t table, property_id_t property, ZoneOp op,
        const Value& value) const override {
        std::lock_guard lock(mutex_);
        return base_.segmentsMatching(table, property, op, value);
    }
    void prefetch(table_id_t table, const std::vector<property_id_t>& columns, uint32_t segment) const override {
        std::lock_guard lock(mutex_);
        base_.prefetch(table, columns, segment);
    }
    uint64_t distinctCount(table_id_t table, property_id_t property) const override {
        std::lock_guard lock(mutex_);
        return base_.distinctCount(table, property);
    }

private:
    const GraphReader& base_;
    mutable std::mutex mutex_;
};

// EE-24: what a worker on another device reads through: every call hops to the device storage is on
// and back, across host memory.
class RemoteReader final : public GraphReader {
public:
    RemoteReader(const GraphReader& base, int home, int here) : base_(base), home_(home), here_(here) {}

    const catalog::Catalog& catalog() const override { return base_.catalog(); }
    uint64_t numRows(table_id_t table) const override { return base_.numRows(table); }
    uint64_t numOffsets(table_id_t table) const override { return base_.numOffsets(table); }
    uint32_t numSegments(table_id_t table) const override { return base_.numSegments(table); }
    Chunk readSegment(table_id_t table, uint32_t segment, const std::vector<property_id_t>& columns) const override {
        gpu::useDevice(home_);
        return bringBack(base_.readSegment(table, segment, columns));
    }
    Chunk gather(table_id_t table, const cudf::column_view& rows, const std::vector<property_id_t>& columns) const override {
        HostTable ids(cudf::table_view({rows}));
        gpu::useDevice(home_);
        auto there = ids.toDevice();
        return bringBack(base_.gather(table, there->view().column(0), columns));
    }
    std::unique_ptr<cudf::column> lookupPrimaryKey(table_id_t nodeTable, const cudf::column_view& keys) const override {
        HostTable sent(cudf::table_view({keys}));
        gpu::useDevice(home_);
        auto there = sent.toDevice();
        auto column = base_.lookupPrimaryKey(nodeTable, there->view().column(0));
        std::vector<std::unique_ptr<cudf::column>> one;
        one.push_back(std::move(column));
        Chunk chunk;
        chunk.table = std::make_unique<cudf::table>(std::move(one));
        return std::move(bringBack(std::move(chunk)).table->release()[0]);
    }
    std::shared_ptr<const graph::Topology> topology(table_id_t) const override {
        throw InternalException("adjacency is not available on this device");
    }
    std::shared_ptr<const void> tableVersion(table_id_t table) const override { return base_.tableVersion(table); }
    uint64_t tableVersionNumber(table_id_t table) const override { return base_.tableVersionNumber(table); }
    std::optional<RowChanges> changesSince(table_id_t table, uint64_t version) const override {
        return base_.changesSince(table, version);
    }
    std::optional<ColumnStatistics> columnStatistics(table_id_t table, property_id_t property) const override {
        return base_.columnStatistics(table, property);
    }
    std::vector<uint32_t> segmentsMatching(table_id_t table, property_id_t property, ZoneOp op,
        const Value& value) const override {
        return base_.segmentsMatching(table, property, op, value);
    }
    void prefetch(table_id_t, const std::vector<property_id_t>&, uint32_t) const override {}
    uint64_t distinctCount(table_id_t table, property_id_t property) const override {
        return base_.distinctCount(table, property);
    }

private:
    // Called on the home device with what it produced; returns on this worker's device.
    Chunk bringBack(Chunk chunk) const {
        HostTable host(chunk.table->view());
        host.finishTransfer();
        gpu::stream().sync();
        gpu::useDevice(here_);
        Chunk out;
        out.table = host.toDevice();
        out.names = std::move(chunk.names);
        out.types = std::move(chunk.types);
        return out;
    }

    const GraphReader& base_;
    int home_, here_;
};

std::string MorselDriver::details() const {
    std::string s = std::to_string(streams_) + " streams";
    if (devices_.size() > 1) {
        s += " on GPUs";
        for (auto d : devices_) {
            s += " " + std::to_string(d);
        }
    }
    return s;
}

bool MorselDriver::canDrive(const PhysicalOperator& op, bool severalDevices) {
    const PhysicalOperator* at = &op;
    while (at) {
        if (dynamic_cast<const ScanTable*>(at)) {
            return true;
        }
        if (!at->cloneable() || at->numChildren() != 1) {
            return false;
        }
        if (severalDevices && (dynamic_cast<const Extend*>(at) || at->name() == "ValidTimeExtend")) { // temporal hook (TE-01)
            return false;
        }
        at = &at->child();
    }
    return false;
}

MorselDriver::MorselDriver(OperatorPtr pipeline, int streams, std::vector<int> devices)
    : PhysicalOperator(children(std::move(pipeline))), streams_(streams), devices_(std::move(devices)),
      cursor_(schema_) {
    schema_ = child().schema();
}

MorselDriver::~MorselDriver() {
    stopWorkers();
}

void MorselDriver::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    stopWorkers();
    morsels_.clear();
    results_.clear();
    copies_.clear();
    nextMorsel_ = emitting_ = 0;
    stop_ = false;
    PhysicalOperator* at = &child();
    while (!dynamic_cast<ScanTable*>(at)) {
        at = &at->child();
    }
    auto* scan = static_cast<ScanTable*>(at);
    for (const auto& [table, segment] : scan->morsels(*ctx.reader, ctx.parameterTable.get(), ctx.parameters)) {
        morsels_.push_back({table, segment});
    }
    // EE-22: streams are shared between the queries of the process.
    reservedStreams_ = morsels_.size() >= 2 ? QueryAdmission::instance().reserveStreams(streams_) : 0;
    inlineRun_ = reservedStreams_ < 2;
    if (inlineRun_) {
        QueryAdmission::instance().releaseStreams(reservedStreams_);
        reservedStreams_ = 0;
        return;
    }
    results_.resize(morsels_.size());
    reader_ = std::make_unique<SerializedReader>(*ctx.reader);
    workerContext_ = std::make_unique<ExecContext>(ctx);
    workerContext_->reader = reader_.get();
    workerContext_->transaction = nullptr;
    // NEW-8: volatile expressions (RANDOM, GEN_RANDOM_UUID, SETSEED) never reach workers: every cloneable operator
    // requires stable() expressions. Should one ever get there, it must not write the session's seed from
    // several threads.
    workerContext_->sessionSeed = nullptr;
    threadContext_ = StatementThreadContext::capture();
    for (int w = 0; w < reservedStreams_; w++) {
        copies_.push_back(child().clonePipeline());
    }
    gpu::stream().sync(); // what opening the pipeline did is visible to the workers
    for (int w = 0; w < reservedStreams_; w++) {
        workers_.emplace_back("creek-morsel", [this, w] { work(w); }, w);
    }
}

void MorselDriver::stopWorkers() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    workerWake_.notify_all();
    for (auto& w : workers_) {
        w.join();
    }
    workers_.clear();
    if (reservedStreams_ > 0) {
        QueryAdmission::instance().releaseStreams(reservedStreams_);
        reservedStreams_ = 0;
    }
}

void MorselDriver::closeImpl() {
    stopWorkers();
    for (auto& copy : copies_) {
        child().addStatsFrom(*copy);
    }
    copies_.clear();
    results_.clear();
    reader_.reset();
    workerContext_.reset();
    threadContext_ = {};
    PhysicalOperator::closeImpl();
}

void MorselDriver::work(int workerIndex) {
    nameThisThread("creek-morsel", workerIndex);
    gpu::bindThread();
    ExecContext ctx(*workerContext_);
    gpu::QueryMemoryScope quota(ctx.memoryAccount); // OPS-06: allocations count for the statement
    StatementThreadScope statement(threadContext_); // ARCH-H3: session zone, USE, interrupt, ledger statement
    // EE-24: which device this worker runs on.
    const bool remote = devices_.size() > 1 && static_cast<size_t>(workerIndex) % devices_.size() != 0;
    std::unique_ptr<RemoteReader> remoteReader;
    if (remote) {
        const int here = devices_[static_cast<size_t>(workerIndex) % devices_.size()];
        gpu::useDevice(here);
        remoteReader = std::make_unique<RemoteReader>(*reader_, devices_[0], here);
        ctx.reader = remoteReader.get();
    }
    auto& pipeline = *copies_[static_cast<size_t>(workerIndex)];
    PhysicalOperator* at = &pipeline;
    while (!dynamic_cast<ScanTable*>(at)) {
        at = &at->child();
    }
    auto* scan = static_cast<ScanTable*>(at);
    // Results not yet taken: enough for every worker to stay busy without filling the device.
    const size_t window = static_cast<size_t>(2 * streams_);
    constexpr size_t QUEUED_PER_MORSEL = 4;
    while (true) {
        size_t m = 0;
        {
            std::unique_lock lock(mutex_);
            workerWake_.wait(lock, [&] {
                return stop_ || nextMorsel_ >= morsels_.size() || nextMorsel_ < emitting_ + window;
            });
            if (stop_ || nextMorsel_ >= morsels_.size()) {
                return;
            }
            m = nextMorsel_++;
        }
        try {
            scan->setMorsel(morsels_[m].table, morsels_[m].segment);
            pipeline.open(ctx);
            while (true) {
                std::optional<FactorizedChunk> chunk;
                if (ctx.factorize) {
                    chunk = pipeline.nextFactorized(ctx);
                } else if (auto flat = pipeline.next(ctx)) {
                    chunk = FactorizedChunk::fromFlat(std::move(*flat));
                }
                if (!chunk) {
                    break;
                }
                Piece piece;
                if (remote) {
                    auto flat = chunk->flatten(schema_);
                    piece.remote = std::make_shared<HostTable>(flat.table->view());
                    piece.remote->finishTransfer();
                } else {
                    piece.chunk = std::move(chunk);
                }
                gpu::stream().sync(); // the consumer runs on another stream
                std::unique_lock lock(mutex_);
                workerWake_.wait(lock, [&] {
                    return stop_ || m == emitting_ || results_[m].chunks.size() < QUEUED_PER_MORSEL;
                });
                if (stop_) {
                    pipeline.close();
                    return;
                }
                results_[m].chunks.push_back(std::move(piece));
                consumerWake_.notify_all();
            }
            pipeline.close();
            gpu::stream().sync();
            std::lock_guard lock(mutex_);
            results_[m].finished = true;
        } catch (...) {
            if (gpu::Thread::thisThreadAbandoned()) {
                gpu::parkThread(); // the statement ended without this worker (EE-35): touch nothing of it
            }
            try {
                pipeline.close();
            } catch (...) {
            }
            std::lock_guard lock(mutex_);
            results_[m].error = std::current_exception();
            results_[m].finished = true;
        }
        consumerWake_.notify_all();
    }
}

std::optional<FactorizedChunk> MorselDriver::nextFromWorkers(ExecContext& ctx) {
    std::unique_lock lock(mutex_);
    while (emitting_ < results_.size()) {
        auto& result = results_[emitting_];
        if (!result.chunks.empty()) {
            auto piece = std::move(result.chunks.front());
            result.chunks.pop_front();
            workerWake_.notify_all();
            if (piece.remote) {
                lock.unlock();
                return FactorizedChunk::fromFlat(makeChunk(piece.remote->toDevice(), schema_));
            }
            return std::move(piece.chunk);
        }
        if (result.finished) {
            if (result.error) {
                std::rethrow_exception(result.error);
            }
            emitting_++;
            workerWake_.notify_all();
            continue;
        }
        // A worker is busy on this morsel; keep answering to interrupts while waiting.
        consumerWake_.wait_for(lock, std::chrono::milliseconds(2));
        lock.unlock();
        ctx.checkInterrupt();
        lock.lock();
    }
    return std::nullopt;
}

std::optional<FactorizedChunk> MorselDriver::nextFactorizedImpl(ExecContext& ctx) {
    if (inlineRun_) {
        return pullFactorized(0, ctx);
    }
    return nextFromWorkers(ctx);
}

std::optional<Chunk> MorselDriver::nextImpl(ExecContext& ctx) {
    if (inlineRun_) {
        return child().next(ctx);
    }
    while (true) {
        if (auto piece = cursor_.next()) {
            return piece;
        }
        auto chunk = nextFromWorkers(ctx);
        if (!chunk) {
            return std::nullopt;
        }
        cursor_.set(std::move(*chunk), ctx.chunkRows);
    }
}

} // namespace creekdb::processor
