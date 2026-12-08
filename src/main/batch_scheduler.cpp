#include "main/batch_scheduler.h"

#include <algorithm>

#include <cudf/copying.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"

namespace creekdb::main {

std::unique_ptr<QueryResultImpl> BatchScheduler::submit(const std::string& statement,
    const Parameters& parameters, std::chrono::milliseconds window, size_t maxBatch, const RunBatch& run,
    const Cancel& cancel) {
    using Clock = std::chrono::steady_clock;
    // A waiter looks at its own interrupt and deadline this often.
    constexpr auto tick = std::chrono::milliseconds(2);
    maxBatch = std::max<size_t>(1, maxBatch);
    auto request = std::make_shared<Request>();
    request->parameters = parameters;
    // The caller's own reason to stop waiting, or nullptr.
    auto stopped = [&]() -> const char* {
        if (cancel.interrupted && cancel.interrupted()) {
            return "Query was interrupted.";
        }
        if (cancel.deadline && Clock::now() > *cancel.deadline) {
            return "Query exceeded the timeout.";
        }
        return nullptr;
    };
    std::unique_lock lock(mutex_);
    auto& slot = queues_[statement];
    if (!slot) {
        slot = std::make_unique<Queue>();
    }
    Queue& queue = *slot;
    queue.waiters++;
    queue.pending.push_back(request);
    stats_.requests++;
    if (queue.pending.size() >= maxBatch) {
        queue.cv.notify_all();
    }
    auto leave = [&](std::unique_ptr<QueryResultImpl> result) {
        // Queues are keyed by statement text and settings, so a long-lived process would otherwise keep one
        // per combination forever. Nobody else is inside submit() for this queue when waiters reaches 0
        // (every waiter holds the lock here before leaving), so the condition variable is safe to destroy.
        if (--queue.waiters == 0 && queue.pending.empty()) {
            queues_.erase(statement);
        }
        return result;
    };
    auto queued = [&] { return std::find(queue.pending.begin(), queue.pending.end(), request) != queue.pending.end(); };
    auto giveUp = [&](const char* why) {
        // Still queued: nobody runs it. Taken by a leader: the batch computes it and the answer is dropped.
        auto it = std::find(queue.pending.begin(), queue.pending.end(), request);
        if (it != queue.pending.end()) {
            queue.pending.erase(it);
        }
        stats_.canceled++;
        queue.cv.notify_all();
        return leave(QueryResultImpl::failure(why));
    };
    while (!request->done) {
        if (const char* why = stopped()) {
            return giveUp(why);
        }
        if (queue.leaderWaiting || !queued()) {
            // Someone else leads, or this request runs in a batch: wait for the answer.
            queue.cv.wait_for(lock, tick);
            continue;
        }
        // Lead the next batch: wait for the window to fill, then take up to maxBatch requests.
        queue.leaderWaiting = true;
        const auto deadline = Clock::now() + window;
        const char* why = nullptr;
        while (queue.pending.size() < maxBatch && Clock::now() < deadline && !(why = stopped())) {
            queue.cv.wait_until(lock, std::min(deadline, Clock::now() + tick));
        }
        queue.leaderWaiting = false;
        if (why || (why = stopped())) {
            return giveUp(why); // the notify lets another request lead
        }
        auto take = std::min(queue.pending.size(), maxBatch);
        std::vector<std::shared_ptr<Request>> batch(queue.pending.begin(),
            queue.pending.begin() + static_cast<long>(take));
        queue.pending.erase(queue.pending.begin(), queue.pending.begin() + static_cast<long>(take));
        stats_.batches++;
        stats_.largestBatch = std::max<uint64_t>(stats_.largestBatch, take);
        queue.cv.notify_all(); // a request left behind can lead the next batch
        lock.unlock();

        std::vector<Parameters> sets;
        for (const auto& r : batch) {
            sets.push_back(r->parameters);
        }
        std::vector<std::unique_ptr<QueryResultImpl>> results;
        bool batchStopped = false; // by the leader's interrupt or timeout
        try {
            if (batch.size() == 1 && batch[0] == request && cancel.alone) {
                results.push_back(cancel.alone(sets[0]));
            } else if (auto result = run(sets); !result->success) {
                batchStopped = result->stopped;
                for (size_t i = 0; i < batch.size(); i++) {
                    auto it = result->batchErrors.find(static_cast<int64_t>(i));
                    results.push_back(QueryResultImpl::failure(
                        it != result->batchErrors.end() ? it->second : result->errorMessage));
                }
            } else {
                auto errors = result->batchErrors;
                results = split(*result, batch.size());
                for (const auto& [q, message] : errors) {
                    results.at(static_cast<size_t>(q)) = QueryResultImpl::failure(message);
                }
            }
        } catch (const std::exception& e) {
            batchStopped = dynamic_cast<const InterruptException*>(&e) || dynamic_cast<const TimeoutException*>(&e);
            results.clear();
            for (size_t i = 0; i < batch.size(); i++) {
                results.push_back(QueryResultImpl::failure(e.what()));
            }
        }
        // The other requests read these results on their own threads, so on other streams.
        gpu::stream().sync();
        // The leader's interrupt or timeout stopped the batch: that is the leader's error only (KERN-O8: a
        // stopped batch is not re-run set by set). The others did not ask to stop; they go back to the front
        // of the queue and one of them leads the next batch.
        const bool leaderInterrupted = batchStopped;
        lock.lock();
        std::vector<std::shared_ptr<Request>> again;
        for (size_t i = 0; i < batch.size(); i++) {
            if (leaderInterrupted && batch[i] != request && !results[i]->success) {
                again.push_back(batch[i]);
                continue;
            }
            batch[i]->result = std::move(results[i]);
            batch[i]->done = true;
        }
        if (!again.empty()) {
            stats_.requeued += again.size();
            queue.pending.insert(queue.pending.begin(), again.begin(), again.end());
        }
        queue.cv.notify_all();
    }
    return leave(std::move(request->result));
}

BatchScheduler::Stats BatchScheduler::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

std::vector<std::unique_ptr<QueryResultImpl>> BatchScheduler::split(QueryResultImpl& batch, size_t n) {
    auto device = batch.releaseDevice();
    std::vector<std::string> names(batch.names.begin() + 1, batch.names.end());
    std::vector<LogicalType> types(batch.types.begin() + 1, batch.types.end());
    if (n == 1) {
        // One request: every row is its own; nothing to sort or cut.
        auto columns = device->release();
        columns.erase(columns.begin());
        Chunk chunk{std::make_unique<cudf::table>(std::move(columns)), names, types};
        auto r = QueryResultImpl::fromChunk(std::move(chunk));
        r->compileMs = batch.compileMs;
        r->executionMs = batch.executionMs;
        std::vector<std::unique_ptr<QueryResultImpl>> one;
        one.push_back(std::move(r));
        return one;
    }
    auto view = device->view();
    // Rows of each query together, in their order within the query.
    auto order = cudf::stable_sorted_order(view.select({0}), {cudf::order::ASCENDING},
        {cudf::null_order::AFTER}, gpu::stream());
    auto sorted = processor::gatherTable(view, order->view());
    auto q = sorted->view().select({0});
    auto needles = processor::sequenceColumn(static_cast<cudf::size_type>(n));
    auto ends = cudf::upper_bound(q, cudf::table_view({needles->view()}), {cudf::order::ASCENDING},
        {cudf::null_order::AFTER}, gpu::stream());
    auto endRows = processor::copyInt64ToHost(ends->view());
    std::vector<cudf::size_type> splits;
    for (size_t i = 0; i + 1 < n; i++) {
        splits.push_back(static_cast<cudf::size_type>(endRows[i]));
    }
    std::vector<cudf::size_type> rest(static_cast<size_t>(sorted->num_columns() - 1));
    for (size_t c = 0; c < rest.size(); c++) {
        rest[c] = static_cast<cudf::size_type>(c + 1);
    }
    auto columns = sorted->view().select(rest);
    // cudf::split gives a single part for a table without rows.
    auto parts = sorted->num_rows() == 0 ? std::vector<cudf::table_view>(n, columns) : cudf::split(columns, splits);
    std::vector<std::unique_ptr<QueryResultImpl>> out;
    for (size_t i = 0; i < n; i++) {
        Chunk chunk{std::make_unique<cudf::table>(parts[i], gpu::stream()), names, types};
        auto r = QueryResultImpl::fromChunk(std::move(chunk));
        r->compileMs = batch.compileMs;
        r->executionMs = batch.executionMs;
        out.push_back(std::move(r));
    }
    return out;
}

} // namespace creekdb::main
