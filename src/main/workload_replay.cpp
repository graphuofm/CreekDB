#include "creekdb/workload_replay.h"
#include "common/gpu_thread.h"
#include "common/thread_name.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#include "main/batch_scheduler.h"
#include "main/database_impl.h"

namespace creekdb {

namespace {

using Clock = std::chrono::steady_clock;

std::vector<std::string> splitTabs(const std::string& line) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        auto tab = line.find('\t', start);
        fields.push_back(line.substr(start, tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) {
            return fields;
        }
        start = tab + 1;
    }
}

std::string unescape(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == 't' || text[i + 1] == 'n')) {
            out += text[i + 1] == 't' ? '\t' : '\n';
            i++;
        } else {
            out += text[i];
        }
    }
    return out;
}

Value parseValue(const std::string& text, size_t line) {
    if (text == "null") {
        return Value();
    }
    if (text == "true" || text == "false") {
        return Value(text == "true");
    }
    if (text.size() >= 2 && text.front() == '\'' && text.back() == '\'') {
        return Value(text.substr(1, text.size() - 2));
    }
    int64_t integer = 0;
    auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), integer);
    if (ec == std::errc() && end == text.data() + text.size()) {
        return Value(integer);
    }
    try {
        size_t used = 0;
        double d = std::stod(text, &used);
        if (used == text.size()) {
            return Value(d);
        }
    } catch (const std::exception&) {
    }
    throw RuntimeException("Workload log line " + std::to_string(line) + ": cannot read the value " + text + ".");
}

double quantile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) {
        return 0;
    }
    auto i = static_cast<size_t>(q * static_cast<double>(sorted.size() - 1) + 0.5);
    return sorted[std::min(i, sorted.size() - 1)];
}

} // namespace

std::vector<ReplayEntry> readWorkloadLog(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw RuntimeException("Cannot read the workload log " + path + ".");
    }
    std::vector<ReplayEntry> entries;
    std::string line;
    size_t number = 0;
    while (std::getline(in, line)) {
        number++;
        if (line.empty() || line[0] == '#') {
            continue;
        }
        auto fields = splitTabs(line);
        if (fields.size() < 2) {
            throw RuntimeException("Workload log line " + std::to_string(number) +
                                   ": expected <arrival ms> TAB <statement> [TAB name=value ...].");
        }
        ReplayEntry e;
        try {
            size_t used = 0;
            e.arrivalMs = std::stod(fields[0], &used);
            if (used != fields[0].size()) {
                throw std::invalid_argument(fields[0]);
            }
        } catch (const std::exception&) {
            throw RuntimeException("Workload log line " + std::to_string(number) + ": bad arrival time " + fields[0] + ".");
        }
        e.statement = unescape(fields[1]);
        for (size_t i = 2; i < fields.size(); i++) {
            auto eq = fields[i].find('=');
            if (eq == std::string::npos || eq == 0) {
                throw RuntimeException("Workload log line " + std::to_string(number) + ": expected name=value, got " +
                                       fields[i] + ".");
            }
            e.parameters.emplace(fields[i].substr(0, eq), parseValue(fields[i].substr(eq + 1), number));
        }
        entries.push_back(std::move(e));
    }
    return entries;
}

ReplayReport replayWorkload(Database& database, const std::vector<ReplayEntry>& entries, const ReplayOptions& options) {
    ReplayReport report;
    report.requests.resize(entries.size());
    const auto before = database.impl().batchScheduler().stats();
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<size_t> queue;
    bool finished = false;
    const auto speed = options.speed > 0 ? options.speed : 1;
    const auto arrival = [&](size_t i) { return entries[i].arrivalMs / speed; };

    // Connections and their prepared statements exist before the clock starts.
    const size_t workers = std::max<size_t>(1, std::min(options.connections, std::max<size_t>(entries.size(), 1)));
    std::vector<std::unique_ptr<Connection>> connections;
    for (size_t w = 0; w < workers; w++) {
        connections.push_back(std::make_unique<Connection>(&database));
        auto window = connections.back()->query("CALL gpu_batch_window_ms = " + std::to_string(options.batchWindowMs));
        auto maxBatch = connections.back()->query("CALL gpu_max_batch = " + std::to_string(options.maxBatch));
        if (!window->isSuccess() || !maxBatch->isSuccess()) {
            throw RuntimeException("Replay: " + (window->isSuccess() ? maxBatch : window)->getErrorMessage());
        }
    }
    std::vector<std::map<std::string, std::unique_ptr<PreparedStatement>>> preparedOf(workers);
    for (size_t w = 0; w < workers; w++) {
        for (const auto& e : entries) {
            auto& slot = preparedOf[w][e.statement];
            if (!slot) {
                slot = connections[w]->prepare(e.statement);
            }
        }
    }
    Clock::time_point start;
    std::vector<gpu::Thread> threads; // not waited for on a lost GPU context (common/gpu_thread.h)
    for (size_t w = 0; w < workers; w++) {
        threads.emplace_back("creek-replay", [&, w] {
            auto& prepared = preparedOf[w];
            while (true) {
                size_t i = 0;
                {
                    std::unique_lock lock(mutex);
                    ready.wait(lock, [&] { return finished || !queue.empty(); });
                    if (queue.empty()) {
                        return;
                    }
                    i = queue.front();
                    queue.pop_front();
                }
                const auto& e = entries[i];
                auto result = connections[w]->execute(prepared[e.statement].get(), e.parameters);
                if (gpu::Thread::thisThreadAbandoned()) {
                    gpu::parkThread(); // the replay returned without this worker (EE-35)
                }
                if (result->isSuccess()) {
                    // A client has its answer when the rows are on the host.
                    const auto rows = result->getNumRows(), columns = result->getNumColumns();
                    for (uint64_t row = 0; row < rows; row += main::QueryResultImpl::HOST_BLOCK_ROWS) {
                        for (uint64_t c = 0; c < columns; c++) {
                            (void)result->getValue(row, c);
                        }
                    }
                }
                auto end = Clock::now();
                auto& r = report.requests[i];
                r.arrivalMs = e.arrivalMs;
                r.latencyMs = std::chrono::duration<double, std::milli>(end - start).count() - arrival(i);
                r.success = result->isSuccess();
                if (r.success) {
                    r.rows = result->getNumRows();
                    if (options.onResult) {
                        options.onResult(i, *result);
                    }
                } else {
                    r.error = result->getErrorMessage();
                }
            }
        }, static_cast<int>(w));
    }
    // Requests in order of arrival time.
    std::vector<size_t> order(entries.size());
    for (size_t i = 0; i < order.size(); i++) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return entries[a].arrivalMs < entries[b].arrivalMs; });
    start = Clock::now();
    for (auto i : order) {
        std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                                                  std::chrono::duration<double, std::milli>(arrival(i))));
        {
            std::lock_guard lock(mutex);
            queue.push_back(i);
        }
        ready.notify_one();
    }
    {
        std::lock_guard lock(mutex);
        finished = true;
    }
    ready.notify_all();
    for (auto& t : threads) {
        t.join();
    }
    report.durationMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::vector<double> latencies;
    double sum = 0;
    for (const auto& r : report.requests) {
        report.failed += r.success ? 0 : 1;
        latencies.push_back(r.latencyMs);
        sum += r.latencyMs;
    }
    std::sort(latencies.begin(), latencies.end());
    report.meanMs = latencies.empty() ? 0 : sum / static_cast<double>(latencies.size());
    report.p50Ms = quantile(latencies, 0.5);
    report.p90Ms = quantile(latencies, 0.9);
    report.p99Ms = quantile(latencies, 0.99);
    report.maxMs = latencies.empty() ? 0 : latencies.back();
    report.throughput = report.durationMs > 0 ? static_cast<double>(entries.size()) * 1000 / report.durationMs : 0;
    const auto after = database.impl().batchScheduler().stats();
    report.batches = after.batches - before.batches;
    report.largestBatch = after.largestBatch;
    return report;
}

std::string ReplayReport::toString() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
        "%zu requests, %llu failed, %.1f ms, %.1f requests/s; latency ms: mean %.3f p50 %.3f p90 %.3f p99 %.3f "
        "max %.3f; %llu batches, largest %llu",
        requests.size(), static_cast<unsigned long long>(failed), durationMs, throughput, meanMs, p50Ms, p90Ms, p99Ms,
        maxMs, static_cast<unsigned long long>(batches), static_cast<unsigned long long>(largestBatch));
    return buf;
}

} // namespace creekdb
