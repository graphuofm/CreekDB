#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <unistd.h>

#include "common/gpu.h"
#include "common/thread_name.h"

// A thread of the engine that makes CUDA calls (EE-35). Two measured properties of the CUDA runtime decide how such
// a thread may end (gpu.h, drainThreadStream): a host thread that returns while its per-thread stream still has work
// queued never finishes exiting, and on a lost context that work can never drain. So:
//   - the thread is named first (nothing inherits its creator's name), then runs its body;
//   - when the body returns on a healthy context the thread's stream is drained and the thread ends;
//   - on a lost context the thread never returns: it is parked until the process ends. (Should the context be lost
//     after the drain, between the wrapper's report and the thread's exit, the thread-exit hook of bindThread() ends
//     the thread without the runtime's clean-up, so the join that follows returns: review 3, C-M1.);
//   - join() returns when the body has returned, and joins the thread only if it was not parked. If the body does
//     not return and the context is lost (a CUDA call that hangs), join() gives up after 2 s: the thread is
//     abandoned. An abandoned body must touch nothing its owner owns when its call returns after all: it asks
//     thisThreadAbandoned() and calls gpu::parkThread().
namespace creekdb::gpu {

class Thread {
public:
    enum class Ended { JOINED, PARKED, ABANDONED };

    Thread() = default;
    Thread(const char* name, std::function<void()> body, int index = -1) : state_(std::make_shared<State>()) {
        thread_ = std::thread([state = state_, name = std::string(name), index, body = std::move(body)] {
            nameThisThread(name.c_str(), index);
            current() = state.get();
            try {
                body();
            } catch (...) {
                // Bodies report their own failures; an exception must not take the process down from here.
            }
            const bool park = state->abandoned.load() || !drainThreadStream();
            {
                std::lock_guard lock(state->mutex);
                state->parked = park;
                state->done = true;
            }
            state->cv.notify_all();
            if (park) {
                parkThread();
            }
        });
    }
    Thread(Thread&&) noexcept = default;
    Thread& operator=(Thread&&) noexcept = default;

    bool joinable() const { return thread_.joinable(); }
    std::thread::id get_id() const { return thread_.get_id(); }

    Ended join() {
        if (!thread_.joinable()) {
            return Ended::JOINED;
        }
        if (::getpid() != state_->process) {
            // A forked child (review 3, C-H2): fork copies the calling thread only, so this thread does not exist
            // here and nobody will ever report it done. Nothing to wait for.
            try {
                thread_.detach();
            } catch (...) {
            }
            return Ended::ABANDONED;
        }
        using Clock = std::chrono::steady_clock;
        std::unique_lock lock(state_->mutex);
        auto nextCheck = Clock::now() + std::chrono::seconds(2);
        while (!state_->cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return state_->done; })) {
            if (Clock::now() < nextCheck) {
                continue;
            }
            nextCheck = Clock::now() + std::chrono::seconds(1);
            lock.unlock();
            bool lost = false;
            try {
                lost = checkContext();
            } catch (...) {
            }
            lock.lock();
            if (lost && !state_->done) {
                state_->abandoned = true;
                break;
            }
        }
        const auto ended = !state_->done ? Ended::ABANDONED : state_->parked ? Ended::PARKED : Ended::JOINED;
        lock.unlock();
        if (ended == Ended::JOINED) {
            thread_.join();
        } else {
            thread_.detach();
        }
        return ended;
    }

    // In a body: its owner stopped waiting for it (join() returned ABANDONED) and may be gone.
    static bool thisThreadAbandoned() {
        const auto* s = current();
        return s && s->abandoned.load();
    }

private:
    struct State {
        std::mutex mutex;
        std::condition_variable cv;
        bool done = false;
        bool parked = false;
        std::atomic<bool> abandoned{false};
        const pid_t process = ::getpid(); // of the creator: a forked child has the object, not the thread
    };
    static State*& current() {
        thread_local State* state = nullptr;
        return state;
    }
    std::shared_ptr<State> state_;
    std::thread thread_;
};

} // namespace creekdb::gpu
