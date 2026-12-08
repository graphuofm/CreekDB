#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "creekdb/creekdb.h"
#include "main/query_result_impl.h"

namespace creekdb::main {

// PL-50: executions of the same read-only prepared statement (by text) that arrive within a
// window are run as one batch (executeBatch) and the batch result is split back by q. The first
// request of a window leads: it waits until the window ends or maxBatch requests have queued,
// takes them, runs the batch on its connection and hands every request its rows. Requests that
// arrive while a batch runs form the next window. Every request is executed exactly once.
//
// Each request keeps its own interrupt and timeout (security review G-22): a waiter that is interrupted
// or passes its deadline leaves with that error, whether its request still waits or already runs in
// someone else's batch (the answer is then dropped); a leader interrupted or timed out while it runs the
// batch fails alone, and the other requests of its batch go back to the queue for the next leader.
class BatchScheduler {
public:
    // Runs a batch for the given parameter sets; returns the result with the leading q column.
    using RunBatch = std::function<std::unique_ptr<QueryResultImpl>(const std::vector<Parameters>&)>;

    // The caller's own way out of the wait.
    struct Cancel {
        std::function<bool()> interrupted; // may be empty
        std::optional<std::chrono::steady_clock::time_point> deadline;
        // When nobody else came inside the window: runs the leader's own request as a plain statement
        // (the batch plan costs a join and a split that one request need not pay). May be empty.
        std::function<std::unique_ptr<QueryResultImpl>(const Parameters&)> alone;
    };

    std::unique_ptr<QueryResultImpl> submit(const std::string& statement, const Parameters& parameters,
        std::chrono::milliseconds window, size_t maxBatch, const RunBatch& run, const Cancel& cancel = {});

    struct Stats {
        uint64_t requests = 0;
        uint64_t batches = 0;
        uint64_t largestBatch = 0;
        uint64_t canceled = 0; // requests that left on their own interrupt or timeout
        uint64_t requeued = 0; // requests put back after their leader was interrupted or timed out
    };
    Stats stats() const;

    // Splits a batched result (leading q column) into one result per parameter set 0..n-1.
    static std::vector<std::unique_ptr<QueryResultImpl>> split(QueryResultImpl& batch, size_t n);

private:
    struct Request {
        Parameters parameters;
        std::unique_ptr<QueryResultImpl> result;
        bool done = false;
    };
    struct Queue {
        std::vector<std::shared_ptr<Request>> pending;
        bool leaderWaiting = false;
        int waiters = 0; // threads inside submit() for this statement; the last one out removes the queue
        std::condition_variable cv;
    };

    mutable std::mutex mutex_;
    std::map<std::string, std::unique_ptr<Queue>> queues_;
    Stats stats_;
};

} // namespace creekdb::main
