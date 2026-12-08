#include "storage/memory_governor.h"

#include <algorithm>
#include <chrono>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "storage/buffer_manager.h"

namespace creekdb::storage {

namespace {

// Statements held memory above this share of the limit: no new ones until one ends.
constexpr double HIGH_WATER = 0.70;

thread_local int depth = 0;

} // namespace

MemoryGovernor& MemoryGovernor::instance() {
    static MemoryGovernor governor;
    return governor;
}

MemoryGovernor::MemoryGovernor() {
    gpu::setAllocationFailureHandler([this](size_t bytes) {
        // Evicting allocates too (compressing, packing for the host tier): such a failure just
        // makes that eviction give up.
        thread_local bool inside = false;
        if (inside) {
            return false;
        }
        // Others may keep filling what is freed here: a few rounds for one allocation, then it
        // fails and the statement retries alone.
        thread_local size_t lastBytes = 0;
        thread_local int rounds = 0;
        rounds = bytes == lastBytes ? rounds + 1 : 0;
        lastBytes = bytes;
        if (rounds >= 8) {
            rounds = 0;
            lastBytes = 0;
            return false;
        }
        inside = true;
        bool freed = false;
        const auto before = totalCacheBytes();
        try {
            freed = releaseCacheMemory(bytes);
        } catch (...) {
        }
        inside = false;
        if (freed) {
            reliefs_++;
        }
        // Enough for this allocation: it goes through unless someone else takes the room, and the next
        // failure of this size is most likely a new allocation. A scan of equal segments asks the same
        // size over and over, and must not run out of rounds.
        if (before >= totalCacheBytes() + bytes) {
            rounds = 0;
        }
        return freed;
    });
}

MemoryGovernor::Stats MemoryGovernor::stats() const {
    std::lock_guard lock(mutex_);
    auto s = stats_;
    s.running = running_;
    s.reliefs = reliefs_;
    s.waiting = waiting_[0] + waiting_[1] + waiting_[2];
    s.reserved = reserved_;
    return s;
}

uint64_t MemoryGovernor::allocatedHeld() const {
    uint64_t used = 0;
    try {
        used = gpu::memoryUsed();
    } catch (const std::exception&) {
        // The pool cannot be asked: on a lost context the statement gets that reason (EE-35), not the pool's error.
        throwIfContextLost(true);
        throw;
    }
    // KERN-E2 note: the cache's bytes include chunks pinned by running scans, which cannot be evicted; the buffer
    // manager does not count pinned bytes (pins are shared_ptr references), so they count as evictable here.
    auto cache = totalCacheBytes();
    return used > cache ? used - cache : 0;
}

uint64_t MemoryGovernor::held() const {
    const auto h = allocatedHeld();
    uint64_t total = h;
    for (const auto& room : rooms_) {
        const auto taken = h > room.heldAtStart ? h - room.heldAtStart : 0;
        total += room.need > taken ? room.need - taken : 0;
    }
    return total;
}

bool MemoryGovernor::tight() const {
    return static_cast<double>(held()) > HIGH_WATER * static_cast<double>(gpu::memoryLimit());
}

void MemoryGovernor::throwIfContextLost(bool ask) {
    if (ask ? gpu::checkContext() : gpu::contextLost()) {
        throw RuntimeException(gpu::contextLostReason());
    }
}

namespace {

// One statement counted as waiting, for as long as this lives: also when the wait ends in an exception, whoever
// throws it and whether or not the lock is held then (audit C-2: a count left behind kept every statement of lower
// priority waiting for good).
class Waiting {
public:
    Waiting(std::unique_lock<std::mutex>& lock, uint64_t& count, std::condition_variable& changed)
        : lock_(lock), count_(count), changed_(changed) {
        count_++;
    }
    ~Waiting() {
        if (!lock_.owns_lock()) {
            lock_.lock();
        }
        count_--;
        changed_.notify_all(); // statements of lower priority may go now
    }
    Waiting(const Waiting&) = delete;
    Waiting& operator=(const Waiting&) = delete;

private:
    std::unique_lock<std::mutex>& lock_;
    uint64_t& count_;
    std::condition_variable& changed_;
};

} // namespace

MemoryGovernor::Ticket MemoryGovernor::admit(const std::function<void()>& check, uint64_t reserve, int priority) {
    if (depth > 0) {
        depth++;
        return Ticket(3);
    }
    throwIfContextLost(false);
    priority = std::clamp(priority, 0, 2);
    const uint64_t limit = gpu::memoryLimit();
    if (reserve > limit) {
        throw RuntimeException("query_memory_quota (" + std::to_string(reserve) +
                               " bytes) is larger than the device memory limit (" + std::to_string(limit) +
                               " bytes): the statement could never start.");
    }
    std::unique_lock lock(mutex_);
    bool waited = false;
    const auto higherWaits = [&] {
        for (int p = priority + 1; p < 3; p++) {
            if (waiting_[p] > 0) {
                return true;
            }
        }
        return false;
    };
    {
        Waiting waiting(lock, waiting_[priority], changed_);
        // The first statement always gets in, so one that only fits alone can run.
        while (alone_ || waitingAlone_ > 0 || waitingRetry_ > 0 || (running_ > 0 && tight()) || higherWaits() ||
               (reserve > 0 && reserved_ + reserve > limit)) {
            waited = true;
            changed_.wait_for(lock, std::chrono::milliseconds(20));
            lock.unlock();
            // A running statement stuck on a lost context never ends: nobody waits for it.
            throwIfContextLost(false);
            if (check) {
                check();
            }
            lock.lock();
        }
    }
    reserved_ += reserve;
    stats_.waits += waited ? 1 : 0;
    stats_.admitted++;
    stats_.admittedByPriority[priority]++;
    if (running_++ == 0) {
        gpu::statementsRunning(true); // audit L-2: the pool is trimmed once none has run for a while
    }
    depth = 1;
    return Ticket(1, reserve);
}

MemoryGovernor::Ticket MemoryGovernor::admitAlone(const std::function<void()>& check) {
    if (depth > 0) {
        depth++;
        return Ticket(3);
    }
    throwIfContextLost(false);
    std::unique_lock lock(mutex_);
    {
        Waiting waiting(lock, waitingAlone_, changed_);
        while (alone_ || running_ > 0) {
            changed_.wait_for(lock, std::chrono::milliseconds(20));
            lock.unlock();
            throwIfContextLost(false);
            if (check) {
                check();
            }
            lock.lock();
        }
    }
    alone_ = true;
    gpu::statementsRunning(true);
    stats_.retries++;
    stats_.retriesAlone++;
    depth = 1;
    return Ticket(2);
}

MemoryGovernor::Ticket MemoryGovernor::admitRetry(const std::function<void()>& check, uint64_t need,
    uint64_t reserve) {
    if (depth > 0) {
        depth++;
        return Ticket(3);
    }
    const uint64_t limit = gpu::memoryLimit();
    if (need == 0 || limit == 0 || need > limit / 2) {
        return admitAlone(check);
    }
    throwIfContextLost(false);
    std::unique_lock lock(mutex_);
    {
        // Counted as waiting: new statements do not start, so the running ones end until there is room. Not all of
        // them, as admitAlone waits for.
        Waiting waiting(lock, waitingRetry_, changed_);
        while (alone_ || waitingAlone_ > 0 || (running_ > 0 && held() + need > limit) ||
               (reserve > 0 && reserved_ + reserve > limit)) {
            changed_.wait_for(lock, std::chrono::milliseconds(20));
            lock.unlock();
            throwIfContextLost(false);
            if (check) {
                check();
            }
            lock.lock();
        }
    }
    reserved_ += reserve;
    const auto id = ++nextRoom_;
    rooms_.push_back({id, need, allocatedHeld()});
    stats_.retries++;
    if (running_++ == 0) {
        gpu::statementsRunning(true);
    }
    depth = 1;
    return Ticket(4, reserve, id);
}

void MemoryGovernor::end(int kind, uint64_t reserved, uint64_t room) {
    std::lock_guard lock(mutex_);
    reserved_ -= reserved;
    if (kind == 4) {
        std::erase_if(rooms_, [&](const Room& r) { return r.id == room; });
    }
    if (kind == 2) {
        alone_ = false;
    } else {
        running_--;
    }
    if (running_ == 0 && !alone_) {
        gpu::statementsRunning(false);
    }
    depth = 0;
    changed_.notify_all();
}

MemoryGovernor::Ticket::Ticket(Ticket&& other) noexcept
    : kind_(other.kind_), reserved_(other.reserved_), room_(other.room_) {
    other.kind_ = 0;
    other.reserved_ = 0;
    other.room_ = 0;
}

MemoryGovernor::Ticket& MemoryGovernor::Ticket::operator=(Ticket&& other) noexcept {
    if (this != &other) {
        release();
        kind_ = other.kind_;
        reserved_ = other.reserved_;
        room_ = other.room_;
        other.kind_ = 0;
        other.reserved_ = 0;
        other.room_ = 0;
    }
    return *this;
}

MemoryGovernor::Ticket::~Ticket() {
    release();
}

void MemoryGovernor::Ticket::release() {
    if (kind_ == 3) {
        depth--;
    } else if (kind_ != 0) {
        MemoryGovernor::instance().end(kind_, reserved_, room_);
    }
    kind_ = 0;
    reserved_ = 0;
    room_ = 0;
}

} // namespace creekdb::storage
