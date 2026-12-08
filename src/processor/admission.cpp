#include "processor/admission.h"

#include <algorithm>
#include <chrono>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

namespace {
constexpr int STREAM_POOL = 16;
constexpr auto POLL = std::chrono::milliseconds(2);
} // namespace

QueryAdmission& QueryAdmission::instance() {
    static QueryAdmission admission;
    return admission;
}

void QueryAdmission::setMaxConcurrent(int n) {
    std::lock_guard lock(mutex_);
    maxConcurrent_ = std::max(1, n);
    changed_.notify_all();
}

QueryAdmission::Ticket QueryAdmission::enter(const ExecContext& ctx) {
    std::unique_lock lock(mutex_);
    bool waited = false;
    const int priority = std::clamp(ctx.priority, 0, 2);
    const auto roomy = [&] {
        for (int p = priority + 1; p < 3; p++) {
            if (waiting_[p] > 0) {
                return false;
            }
        }
        return active_.load(std::memory_order_relaxed) < maxConcurrent_;
    };
    // Counted as waiting until it enters or gives up, whoever throws and whether or not the lock is held then.
    struct Waiting {
        std::unique_lock<std::mutex>& lock;
        int& count;
        std::condition_variable& changed;
        ~Waiting() {
            if (!lock.owns_lock()) {
                lock.lock();
            }
            count--;
            changed.notify_all();
        }
    };
    const auto refuseOnLostContext = [] {
        if (gpu::contextLost()) { // EE-35: the queries it would wait for may never end
            throw RuntimeException(gpu::contextLostReason());
        }
    };
    refuseOnLostContext();
    waiting_[priority]++;
    {
        Waiting waiting{lock, waiting_[priority], changed_};
        while (!roomy()) {
            waited = true;
            changed_.wait_for(lock, POLL);
            lock.unlock();
            refuseOnLostContext();
            ctx.checkInterrupt();
            lock.lock();
        }
    }
    active_++;
    stats_.admitted++;
    if (waited) {
        stats_.waited++;
    }
    return Ticket(this);
}

void QueryAdmission::leave() {
    {
        std::lock_guard lock(mutex_);
        active_--;
    }
    changed_.notify_all();
}

QueryAdmission::Ticket::~Ticket() {
    if (owner_) {
        owner_->leave();
    }
}

int QueryAdmission::reserveStreams(int wanted) {
    std::lock_guard lock(mutex_);
    const int granted = std::clamp(wanted, 0, std::max(0, STREAM_POOL - streamsInUse_));
    streamsInUse_ += granted;
    return granted;
}

void QueryAdmission::releaseStreams(int n) {
    std::lock_guard lock(mutex_);
    streamsInUse_ -= n;
}

int QueryAdmission::waiting() const {
    std::lock_guard lock(mutex_);
    return waiting_[0] + waiting_[1] + waiting_[2];
}

QueryAdmission::Stats QueryAdmission::stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
}

} // namespace creekdb::processor
