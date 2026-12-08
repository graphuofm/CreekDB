// AP-16: ConnectionPool of creekdb/creekdb.h.
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>

#include "common/gpu.h"
#include "common/log.h"
#include "creekdb/creekdb.h"
#include "main/async_runner.h"
#include "main/connection_impl.h"

namespace creekdb {

namespace {
using Result = std::unique_ptr<QueryResult>;
}

struct ConnectionPool::State {
    // Someone who needs a connection: an acquire() call or an async call. interruptAll() cancels
    // the async ones, the pool's destructor all.
    struct Waiter {
        std::function<void(Connection*)> give;
        std::function<void()> cancel;
        bool async = true;
    };

    explicit State(Database* db) : database(db) {}

    // Takes the connection back: a fresh session, then the first in line gets it. Ordered with what
    // the connection still has queued, so a lease may be dropped while its async calls run.
    void release(Connection* connection) {
        try {
            connection->resetSession();
        } catch (const std::exception& e) {
            // A lease's destructor comes here: the connection goes back as it is.
            CREEKDB_LOG(Error, "client", std::string("Could not reset a pooled connection: ") + e.what());
        }
        std::function<void(Connection*)> give;
        {
            std::lock_guard lock(mutex);
            if (waiters.empty()) {
                free.push_back(connection);
                return;
            }
            give = std::move(waiters.front()->give);
            waiters.pop_front();
        }
        give(connection);
    }

    void asyncCallEnded() {
        std::lock_guard lock(mutex);
        asyncCalls--;
        idle.notify_all();
    }

    Database* database;
    mutable std::mutex mutex;
    bool closed = false; // the pool is being destroyed: nobody may start waiting
    std::condition_variable idle;
    size_t asyncCalls = 0; // queued or running; the pool's destructor waits for them
    std::deque<std::shared_ptr<Waiter>> waiters;
    std::vector<Connection*> free;
    // Last member, destroyed first: their threads may still be leaving asyncCallEnded().
    std::vector<std::unique_ptr<Connection>> all;
};

ConnectionPool::Lease::Lease(Lease&& other) noexcept
    : pool_(std::move(other.pool_)), connection_(other.connection_) {
    other.connection_ = nullptr;
}

ConnectionPool::Lease& ConnectionPool::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        release();
        pool_ = std::move(other.pool_);
        connection_ = other.connection_;
        other.connection_ = nullptr;
    }
    return *this;
}

ConnectionPool::Lease::~Lease() {
    release();
}

void ConnectionPool::Lease::release() {
    if (connection_ != nullptr) {
        pool_->release(connection_);
        connection_ = nullptr;
        pool_.reset();
    }
}

ConnectionPool::ConnectionPool(Database* database, size_t size) : state_(std::make_shared<State>(database)) {
    if (size == 0) {
        throw BinderException("A connection pool needs at least one connection.");
    }
    for (size_t i = 0; i < size; i++) {
        state_->all.push_back(std::make_unique<Connection>(database));
        state_->all.back()->impl().setPooled(); // G-3
        state_->free.push_back(state_->all.back().get());
    }
    std::reverse(state_->free.begin(), state_->free.end());
}

ConnectionPool::~ConnectionPool() {
    // A-5: acquire() calls that wait fail too; they hold the state themselves and touch no member.
    std::vector<std::shared_ptr<State::Waiter>> canceled;
    {
        std::lock_guard lock(state_->mutex);
        state_->closed = true;
        canceled.assign(state_->waiters.begin(), state_->waiters.end());
        state_->waiters.clear();
    }
    for (auto& waiter : canceled) {
        waiter->cancel();
    }
    interruptAll();
    std::unique_lock lock(state_->mutex);
    state_->idle.wait(lock, [&] { return state_->asyncCalls == 0; });
}

ConnectionPool::Lease ConnectionPool::acquire() {
    auto lease = tryAcquire(std::chrono::milliseconds::max());
    return std::move(*lease);
}

std::optional<ConnectionPool::Lease> ConnectionPool::tryAcquire(std::chrono::milliseconds wait) {
    // A-5: the pool may be destroyed while this call waits; nothing below reads a member.
    const std::shared_ptr<State> state = state_;
    auto slot = std::make_shared<std::promise<Connection*>>();
    auto future = slot->get_future();
    auto waiter = std::make_shared<State::Waiter>();
    {
        std::lock_guard lock(state->mutex);
        if (state->closed) {
            throw RuntimeException("The connection pool is closed.");
        }
        if (!state->free.empty()) {
            auto* connection = state->free.back();
            state->free.pop_back();
            return Lease(state, connection);
        }
        if (wait <= std::chrono::milliseconds::zero()) {
            return std::nullopt;
        }
        waiter->give = [slot](Connection* connection) { slot->set_value(connection); };
        waiter->cancel = [slot] {
            slot->set_exception(std::make_exception_ptr(RuntimeException("The connection pool was closed.")));
        };
        waiter->async = false;
        state->waiters.push_back(waiter);
    }
    if (wait != std::chrono::milliseconds::max() && future.wait_for(wait) != std::future_status::ready) {
        std::lock_guard lock(state->mutex);
        auto it = std::find(state->waiters.begin(), state->waiters.end(), waiter);
        if (it != state->waiters.end()) {
            state->waiters.erase(it);
            return std::nullopt;
        }
        // Someone gave it a connection, or closed the pool, just now.
    }
    return Lease(state, future.get());
}

std::future<Result> ConnectionPool::submit(std::function<Result(Connection&)> work) {
    auto promise = std::make_shared<std::promise<Result>>();
    auto result = promise->get_future();
    auto* state = state_.get();
    auto waiter = std::make_shared<State::Waiter>();
    waiter->cancel = [promise, state] {
        promise->set_value(std::make_unique<QueryResult>(
            main::QueryResultImpl::failure("Interrupt error: Query was interrupted before it started.")));
        state->asyncCallEnded();
    };
    waiter->give = [promise, state, work = std::move(work)](Connection* connection) {
        auto* runner = connection->async_.get();
        runner->post(
            [promise, state, work, connection, baseline = runner->interruptState()->requests.load()] {
                Result r;
                try {
                    connection->impl().setInterruptBaseline(baseline); // interruptAll from now on counts
                    r = work(*connection);
                    gpu::bindThread();
                    gpu::stream().sync();
                } catch (const std::exception& e) {
                    r = std::make_unique<QueryResult>(main::QueryResultImpl::failure(e.what()));
                } catch (...) {
                    r = std::make_unique<QueryResult>(main::QueryResultImpl::failure("Runtime error: unknown error"));
                }
                // Back in the pool before the caller sees the result.
                state->release(connection);
                promise->set_value(std::move(r));
                state->asyncCallEnded();
            },
            [] {}); // the pool's destructor waits for its async calls before connections go away
    };
    std::unique_lock lock(state_->mutex);
    state_->asyncCalls++;
    if (state_->free.empty()) {
        state_->waiters.push_back(std::move(waiter));
        return result;
    }
    auto* connection = state_->free.back();
    state_->free.pop_back();
    lock.unlock();
    waiter->give(connection);
    return result;
}

std::future<Result> ConnectionPool::queryAsync(std::string query) {
    return submit([query = std::move(query)](Connection& c) { return c.query(query); });
}

std::future<Result> ConnectionPool::executeAsync(PreparedStatement* statement, Parameters parameters) {
    return submit([statement, parameters = std::move(parameters)](Connection& c) { return c.execute(statement, parameters); });
}

std::future<Result> ConnectionPool::executeBatchAsync(PreparedStatement* statement, std::vector<Parameters> parameterSets) {
    return submit([statement, sets = std::move(parameterSets)](Connection& c) { return c.executeBatch(statement, sets); });
}

void ConnectionPool::interruptAll() {
    std::vector<std::shared_ptr<State::Waiter>> canceled;
    {
        std::lock_guard lock(state_->mutex);
        auto& waiters = state_->waiters;
        for (auto it = waiters.begin(); it != waiters.end();) {
            if ((*it)->async) {
                canceled.push_back(*it);
                it = waiters.erase(it);
            } else {
                ++it;
            }
        }
        for (auto& connection : state_->all) {
            connection->interrupt();
        }
    }
    for (auto& waiter : canceled) {
        waiter->cancel();
    }
}

size_t ConnectionPool::size() const {
    return state_->all.size();
}

size_t ConnectionPool::available() const {
    std::lock_guard lock(state_->mutex);
    return state_->free.size();
}

size_t ConnectionPool::waiting() const {
    std::lock_guard lock(state_->mutex);
    return state_->waiters.size();
}

} // namespace creekdb
