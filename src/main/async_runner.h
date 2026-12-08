#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>

#include "common/gpu_thread.h"
#include "creekdb/creekdb.h"
#include "processor/exec_context.h"

namespace creekdb::main {

// AP-16: the thread of a connection's async calls, started by the first one. A connection's session
// is not thread safe, so everything for it runs here in order once the thread exists.
class AsyncRunner {
public:
    using Result = std::unique_ptr<QueryResult>;

    AsyncRunner() = default;
    // Fails what is queued and waits for what is running.
    ~AsyncRunner();

    bool started() const { return started_.load(std::memory_order_acquire); }

    // Queues `work`. A work that throws gives a failed result, like any failed statement.
    std::future<Result> submit(std::function<Result()> work);
    // Queues `run`; `cancel` runs instead if the runner is destroyed first.
    void post(std::function<void()> run, std::function<void()> cancel);

    // Runs `f` in order with the queue and waits for it: right here when there is no thread yet or
    // this is the thread.
    template<typename F>
    auto call(F&& f) -> decltype(f()) {
        using R = decltype(f());
        if (!started() || std::this_thread::get_id() == thread_.get_id()) {
            // Its own reference: the connection's destructor waits for this lock and then destroys
            // the runner (A-2).
            const auto session = session_;
            std::lock_guard lock(*session);
            Owner owner(*this);
            return f();
        }
        std::promise<R> promise;
        auto future = promise.get_future();
        auto run = [&] {
            try {
                if constexpr (std::is_void_v<R>) {
                    f();
                    promise.set_value();
                } else {
                    promise.set_value(f());
                }
            } catch (...) {
                promise.set_exception(std::current_exception());
            }
        };
        post(run, run);
        return future.get();
    }

    // True while the calling thread is inside a call on this session (a callback of a running
    // statement, such as a user function or a progress handler).
    bool runningOnThisThread() const { return owner_.load() == std::this_thread::get_id(); }
    // Returns once no other thread is inside a synchronous call. Not on a lost GPU context: a thread
    // abandoned in a GPU call keeps the session for ever.
    void waitIdle();

    // Outlives the sessions of a pooled connection, so that Connection::interrupt() touches only
    // atomics: no lock, and it can be called from a signal handler (the shell does).
    const std::shared_ptr<processor::InterruptState>& interruptState() const { return interrupt_; }

private:
    struct Task {
        std::function<void()> run;
        std::function<void()> cancel;
    };
    void loop();
    // Marks the session as running on this thread; the session lock is held.
    struct Owner {
        explicit Owner(AsyncRunner& r) : runner(r), previous(r.owner_.exchange(std::this_thread::get_id())) {}
        ~Owner() { runner.owner_.store(previous); }
        AsyncRunner& runner;
        std::thread::id previous;
    };
    std::atomic<std::thread::id> owner_{};

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Task> queue_;
    bool stopping_ = false;
    std::atomic<bool> started_{false};
    gpu::Thread thread_; // not waited for on a lost GPU context (common/gpu_thread.h)
    // Held while working on the session: an async call from another thread starts the thread while
    // a synchronous call is running here. Recursive: a pool's async call makes synchronous calls.
    // Shared with the thread: one abandoned in a GPU call on a lost context (gpu::Thread) still holds it when the
    // runner is destroyed, and a mutex must not be destroyed locked (review 3, C-M2).
    std::shared_ptr<std::recursive_mutex> session_ = std::make_shared<std::recursive_mutex>();
    std::shared_ptr<processor::InterruptState> interrupt_ = std::make_shared<processor::InterruptState>();
};

} // namespace creekdb::main
