#include "main/async_runner.h"

#include "common/gpu.h"
#include "common/thread_name.h"
#include "main/query_result_impl.h"

namespace creekdb::main {

namespace {
std::unique_ptr<QueryResult> failedResult(std::string message) {
    return std::make_unique<QueryResult>(QueryResultImpl::failure(std::move(message)));
}
} // namespace

AsyncRunner::~AsyncRunner() {
    std::deque<Task> left;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        left.swap(queue_);
    }
    wake_.notify_all();
    for (auto& task : left) {
        task.cancel();
    }
    if (thread_.joinable()) {
        thread_.join();
    }
}

void AsyncRunner::waitIdle() {
    if (gpu::contextLost() || runningOnThisThread()) {
        return;
    }
    const auto session = session_;
    std::lock_guard lock(*session);
}

void AsyncRunner::post(std::function<void()> run, std::function<void()> cancel) {
    bool stopped = false;
    {
        std::lock_guard lock(mutex_);
        stopped = stopping_;
        if (!stopped) {
            queue_.push_back({std::move(run), std::move(cancel)});
            if (!started_.load(std::memory_order_relaxed)) {
                thread_ = gpu::Thread("creek-async", [this] { loop(); });
                started_.store(true, std::memory_order_release);
            }
        }
    }
    if (stopped) {
        cancel();
    } else {
        wake_.notify_one();
    }
}

std::future<AsyncRunner::Result> AsyncRunner::submit(std::function<Result()> work) {
    auto promise = std::make_shared<std::promise<Result>>();
    auto future = promise->get_future();
    post(
        [promise, work = std::move(work)] {
            Result result;
            try {
                result = work();
                // The caller may read the result on its own thread and stream.
                gpu::bindThread();
                gpu::stream().sync();
            } catch (const std::exception& e) {
                result = failedResult(e.what());
            } catch (...) {
                result = failedResult("Runtime error: unknown error");
            }
            promise->set_value(std::move(result));
        },
        [promise] {
            promise->set_value(failedResult("Interrupt error: The connection closed before the query started."));
        });
    return future;
}

void AsyncRunner::loop() {
    const auto sessionMutex = session_; // outlives the runner if this thread is abandoned
    while (true) {
        Task task;
        {
            std::unique_lock lock(mutex_);
            wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) {
                return;
            }
            task = std::move(queue_.front());
            queue_.pop_front();
        }
        std::unique_lock session(*sessionMutex);
        {
            Owner owner(*this);
            task.run();
        }
        if (gpu::Thread::thisThreadAbandoned()) {
            session.unlock(); // its own reference: the runner, and the connection, are gone
            gpu::parkThread(); // the connection closed without this thread (EE-35): touch nothing of it
        }
    }
}

} // namespace creekdb::main
