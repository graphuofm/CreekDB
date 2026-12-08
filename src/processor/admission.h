#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>

#include "processor/exec_context.h"

namespace creekdb::processor {

// EE-22: the queries running at once in this process share the device. Past maxConcurrent a query
// waits to enter (and keeps answering to interrupts). Blocking operators' budgets are shares of what
// is free (activeQueries). Worker streams come from a pool shared by all queries (reserveStreams).
// Memory admission and running a query again alone after it ran out of memory are
// storage::MemoryGovernor's (GM-12), around the whole statement.
class QueryAdmission {
public:
    static QueryAdmission& instance();

    class Ticket {
    public:
        Ticket() = default;
        ~Ticket();
        Ticket(Ticket&& other) noexcept : owner_(other.owner_) { other.owner_ = nullptr; }
        Ticket& operator=(Ticket&&) = delete;

    private:
        friend class QueryAdmission;
        explicit Ticket(QueryAdmission* owner) : owner_(owner) {}
        QueryAdmission* owner_ = nullptr;
    };

    Ticket enter(const ExecContext& ctx);
    int activeQueries() const { return active_.load(std::memory_order_relaxed); }
    void setMaxConcurrent(int n);
    int maxConcurrent() const {
        std::lock_guard lock(mutex_);
        return maxConcurrent_;
    }

    // Worker streams: up to `wanted`, at least what is left in the pool.
    int reserveStreams(int wanted);
    void releaseStreams(int n);

    struct Stats {
        uint64_t admitted = 0;
        uint64_t waited = 0; // queries that had to wait to enter
    };
    // Queries waiting to enter now.
    int waiting() const;
    Stats stats() const;

private:
    void leave();
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::atomic<int> active_{0};
    int maxConcurrent_ = 16;
    int streamsInUse_ = 0;
    int waiting_[3] = {}; // OPS-06: by ExecContext::priority; a query does not enter while a higher one waits
    Stats stats_;
};

} // namespace creekdb::processor
