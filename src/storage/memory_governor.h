#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

// Device memory across connections (GM-12). All statements of the process share one memory limit.
// Two things keep them from running each other out of it:
// - Admission: while statements run and the memory they hold (everything but the evictable cache)
//   is above a watermark, a new statement waits for one to end.
// - Retry: a statement that still runs out of memory is rolled back and runs again with the cache
//   emptied (GPU-B7): first beside the others with room reserved for it, when what it needs is known
//   and at most half the limit (admitRetry); if that runs out of memory too, or the need is not known
//   or too large, by itself (admitAlone). If running alone fails as well, the memory really is not
//   there and the statement gets a clean error.
// Allocation failures first evict cache chunks through gpu::setAllocationFailureHandler, which the
// governor installs, so a query never fails while evictable memory remains. What eviction cannot
// answer goes to host memory (gpu.h): "running out" here means the host limit was reached too.
namespace creekdb::storage {

class MemoryGovernor {
public:
    static MemoryGovernor& instance();

    struct Stats {
        uint64_t admitted = 0;
        uint64_t waits = 0;       // statements that waited at admission
        uint64_t retries = 0;     // statements that ran again after running out of memory (alone or with room)
        uint64_t retriesAlone = 0; // of those, the ones that ran alone
        uint64_t reliefs = 0;     // allocation failures saved by evicting cache chunks
        uint64_t running = 0;
        // OPS-06
        uint64_t waiting = 0;                // statements waiting to be admitted now
        uint64_t reserved = 0;               // quotas of the running statements, bytes
        uint64_t admittedByPriority[3] = {}; // LOW, NORMAL, HIGH
    };
    Stats stats() const;

    // Held while a statement runs. Nested statements of the same thread (an attached database)
    // are part of the outer one.
    class Ticket {
    public:
        Ticket() = default;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        Ticket(Ticket&& other) noexcept;
        Ticket& operator=(Ticket&& other) noexcept;
        ~Ticket();
        // A retry that runs beside other statements (admitRetry did not fall back to running alone).
        bool besideOthers() const { return kind_ == 4; }

    private:
        friend class MemoryGovernor;
        explicit Ticket(int kind, uint64_t reserved = 0, uint64_t room = 0)
            : kind_(kind), reserved_(reserved), room_(room) {}
        void release();
        int kind_ = 0; // 0: none, 1: shared, 2: alone, 3: nested, 4: retry with room reserved
        uint64_t reserved_ = 0; // the quota (OPS-06)
        uint64_t room_ = 0;     // kind 4: the id of its room
    };

    // `check` runs while waiting and may throw (interrupt, timeout). On a lost GPU context (EE-35) both return at
    // once, also from a wait, with a RuntimeException of gpu::contextLostReason().
    // OPS-06: `reserve` is the statement's quota (query_memory_quota): it starts only when the quotas of the
    // running statements and its own fit in the device limit, and never when its own alone does not.
    // `priority` 0..2 (LOW, NORMAL, HIGH): a statement does not start while one of higher priority waits.
    Ticket admit(const std::function<void()>& check, uint64_t reserve = 0, int priority = 1);
    // Nested in a statement of the same thread (depth > 0), admitAlone and admitRetry do not wait: the statement
    // would wait for itself.
    Ticket admitAlone(const std::function<void()>& check);
    // GPU-B7: the retry of a statement that ran out of memory, `need` the device bytes it is expected to need. When
    // that is known (not 0) and at most half the limit, it waits only until it fits beside the memory the running
    // statements hold (not cache), with no new statement starting meanwhile, then runs beside them with room for
    // `need`: what it has not taken of that yet counts as held at admission. Otherwise as admitAlone. `reserve`: its
    // quota, reserved as in admit.
    Ticket admitRetry(const std::function<void()>& check, uint64_t need, uint64_t reserve = 0);

private:
    MemoryGovernor();
    void end(int kind, uint64_t reserved, uint64_t room);
    // Allocated device memory, less the cache.
    uint64_t allocatedHeld() const;
    // Device memory the running statements hold: allocatedHeld, plus what each running retry has not yet taken of
    // its room (counted as what was allocated beyond allocatedHeld when it started, an estimate).
    uint64_t held() const;
    bool tight() const;
    // EE-35: throws gpu::contextLostReason() once the context is lost. `ask`: classify a failure first.
    static void throwIfContextLost(bool ask);

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    uint64_t running_ = 0;
    uint64_t reserved_ = 0;
    uint64_t waiting_[3] = {};
    uint64_t waitingAlone_ = 0;
    uint64_t waitingRetry_ = 0;  // retries waiting for room: no new statement starts meanwhile
    struct Room {
        uint64_t id;
        uint64_t need;
        uint64_t heldAtStart; // allocatedHeld() when the retry started
    };
    std::vector<Room> rooms_; // of the running retries
    uint64_t nextRoom_ = 0;
    bool alone_ = false;
    Stats stats_;
    std::atomic<uint64_t> reliefs_{0};
};

} // namespace creekdb::storage
