#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "common/gpu_thread.h"
#include "processor/physical_operator.h"
#include "processor/spill.h"

namespace creekdb::processor {

class ScanTable;

// EE-21: runs a pipeline ending in a scan (ScanTable + filters, projections, gathers, extends) on
// several host threads. A morsel is one segment of the scan. Each worker is a host thread with its
// own copy of the pipeline. Its own kernels go to that thread's default stream, but libcudf and librmm
// use the legacy default stream of the process (gpu.h, stream()), so in this build the workers'
// kernels do not overlap to any effect: every libcudf call, sync and free orders the whole process.
// What the workers do overlap is host work (planning the next kernel, decoding, file reads). Measured:
// gpu_streams 2 and 4 are 3 to 15% slower than 1, with the same answers. Chunks are handed over in
// morsel order, so results are the same as with one stream. Plans get this only with setting
// gpu_streams above 1; a scan of fewer than two morsels runs in the calling thread.
//
// EE-24: with several devices (gpu_devices) workers are dealt out over them. Storage lives on the
// first: a worker elsewhere reads through RemoteReader and hands its chunks back flat, both across
// host memory (there is no NCCL here). A device may repeat, which runs this same path on one card.
// Adjacency lives on the first device too, so pipelines with an Extend stay there.
class MorselDriver final : public PhysicalOperator {
public:
    MorselDriver(OperatorPtr pipeline, int streams, std::vector<int> devices = {});
    ~MorselDriver() override;

    std::string name() const override { return "MorselDriver"; }
    std::string details() const override;
    bool factorizes() const override { return child().factorizes(); }
    // The pipeline is read here or by workers; it brings its own factors.
    bool readsFactorized(size_t) const override { return true; }

    // Whether op is a pipeline this driver can copy and run per morsel.
    static bool canDrive(const PhysicalOperator& op, bool severalDevices = false);

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    struct Morsel {
        size_t table;
        uint32_t segment;
    };
    struct Piece {
        std::optional<FactorizedChunk> chunk;
        std::shared_ptr<HostTable> remote; // from a worker on another device
    };
    struct Result {
        std::deque<Piece> chunks;
        bool finished = false;
        std::exception_ptr error;
    };
    void work(int workerIndex);
    void stopWorkers();
    std::optional<FactorizedChunk> nextFromWorkers(ExecContext& ctx);

    int streams_;
    std::vector<int> devices_;
    bool inlineRun_ = true;
    std::vector<Morsel> morsels_;
    std::vector<Result> results_;
    std::mutex mutex_;
    std::condition_variable workerWake_, consumerWake_;
    size_t nextMorsel_ = 0;
    size_t emitting_ = 0;
    bool stop_ = false;
    std::vector<gpu::Thread> workers_; // not waited for on a lost GPU context (common/gpu_thread.h)
    std::unique_ptr<class SerializedReader> reader_;
    std::unique_ptr<ExecContext> workerContext_;
    StatementThreadContext threadContext_; // ARCH-H3: the statement's thread-locals, for the workers
    FlattenCursor cursor_;
    int reservedStreams_ = 0;
    // Copies of the pipeline, kept until close for their statistics.
    std::vector<OperatorPtr> copies_;
};

} // namespace creekdb::processor
