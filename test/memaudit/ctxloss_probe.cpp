// memaudit: what the engine does after its GPU context is lost, without faulting the GPU. Needs
// gpu::injectContextLoss (commit b596409 of branch cwrite); not part of the committed probes until that is on main.
//
//   ctxloss_probe --db COPY [--mode flag|dead|cuda] [--limit-mib 256] [--low-priority 0|1]
//
// flag: gpu::injectContextLoss(true) only: CUDA calls still work, the engine must stop making them.
// dead: also every GG_CUDA_CHECK and every device allocation fails from then on (gpu::injectCudaErrors,
//       gpu::injectAllocationFailures), which is what a dead context looks like to the engine's own code.
// cuda: the flag and failing GG_CUDA_CHECKs only: allocations still go through the limit, eviction and host memory
//       (use a small --limit-mib so that they do).
// Several connections run statements on their own threads while the loss is injected. Reported: how long each
// in-flight statement takes to come back and with what error, how fast later statements fail, CPU time per thread in
// a quiet window afterwards (a thread that keeps retrying shows here; its stack is printed), CUDA calls in that
// window when run under tools/cupti_count/run.sh, how long closing the database takes, and whether the process exits.
#include <dirent.h>
#include <execinfo.h>
#include <signal.h>
#include <sys/syscall.h>

#include <map>
#include <typeinfo>
#include <mutex>
#include <random>

#include "probe_util.h"

using namespace creekdb;
using namespace probe;

// --trace-throws WORKER: prints the stack of the first exceptions thrown on that worker's thread after the loss
// (throw_trace.c).
extern "C" {
extern __thread int memaudit_trace_throws;
extern volatile int memaudit_loss_injected;
}

namespace {

struct ThreadTime {
    std::string name;
    uint64_t ticks = 0; // utime + stime
    uint64_t systemTicks = 0;
};

std::map<int, ThreadTime> threadTimes() {
    std::map<int, ThreadTime> out;
    DIR* dir = opendir("/proc/self/task");
    if (!dir) {
        return out;
    }
    while (auto* e = readdir(dir)) {
        const int tid = std::atoi(e->d_name);
        if (tid <= 0) {
            continue;
        }
        const std::string stat = readFile("/proc/self/task/" + std::string(e->d_name) + "/stat");
        const auto close = stat.rfind(')');
        const auto open = stat.find('(');
        if (close == std::string::npos || open == std::string::npos) {
            continue;
        }
        std::stringstream rest(stat.substr(close + 2));
        std::string field;
        uint64_t utime = 0, stime = 0;
        for (int i = 3; i <= 15 && rest >> field; i++) {
            if (i == 14) {
                utime = std::stoull(field);
            } else if (i == 15) {
                stime = std::stoull(field);
            }
        }
        out[tid] = {stat.substr(open + 1, close - open - 1), utime + stime, stime};
    }
    closedir(dir);
    return out;
}

void printStack(int) {
    void* frames[48];
    const int n = backtrace(frames, 48);
    const char header[] = "--- stack of a busy thread ---\n";
    (void)!write(2, header, sizeof(header) - 1);
    backtrace_symbols_fd(frames, n, 2);
}

[[noreturn]] void watchdog(const char* what, int seconds, std::atomic<bool>& done) {
    for (int i = 0; i < seconds * 10 && !done; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!done) {
        std::printf("HANG: %s did not finish in %d s; stacks of all threads follow\n", what, seconds);
        std::fflush(stdout);
        for (const auto& [tid, t] : threadTimes()) {
            syscall(SYS_tgkill, getpid(), tid, SIGUSR2);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        _exit(3);
    }
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(3600));
    }
}

} // namespace

int main(int argc, char** argv) {
    const auto get = [&](const char* name, const std::string& fallback) {
        for (int i = 1; i + 1 < argc; i++) {
            if (std::strcmp(argv[i], name) == 0) {
                return std::string(argv[i + 1]);
            }
        }
        return fallback;
    };
    const std::string how = get("--mode", "flag");
    const std::string traced = get("--trace-throws", "");
    const uint64_t limit = std::min<uint64_t>(std::stoull(get("--limit-mib", "256")), 4096) << 20;
    signal(SIGUSR2, printStack);
    using MarkFn = void (*)(const char*, int);
    auto mark = reinterpret_cast<MarkFn>(dlsym(RTLD_DEFAULT, "cupti_mark"));

    SystemConfig config;
    config.gpuMemoryLimit = limit;
    auto db = std::make_unique<Database>(get("--db", ""), config);
    {
        Connection c(db.get());
        must(c, "CREATE NODE TABLE IF NOT EXISTS W(id INT64, x INT64, PRIMARY KEY(id))");
        must(c, "MATCH (a:Person)-[:Knows]->(b:Person) WHERE a.id < 1000 RETURN count(*)");
    }
    struct Worker {
        std::string name, statement;
        bool writes = false;
        std::thread thread;
        std::atomic<int64_t> before{0};
        double firstFailureMs = -1;   // after the injection
        double slowestLaterMs = 0;    // statements started after the first failure
        int64_t laterFailures = 0, laterSuccesses = 0, mentionsLoss = 0;
        std::string firstError, otherError, beforeError;
    };
    std::vector<std::unique_ptr<Worker>> workers;
    const auto add = [&](const char* name, const char* statement, bool writes = false) {
        auto w = std::make_unique<Worker>();
        w->name = name;
        w->statement = statement;
        w->writes = writes;
        workers.push_back(std::move(w));
    };
    add("large join", "MATCH (a:Person)-[:Knows]->(b:Person)-[:Knows]->(c:Person) WHERE a.id < 30000 RETURN c.gender, count(*), sum(c.age)");
    add("point lookup", "MATCH (p:Person {id: $ID}) RETURN p.firstName, p.age");
    add("one hop", "MATCH (p:Person {id: $ID})-[:Knows]->(b:Person) RETURN count(*), max(b.age)");
    add("recursive", "MATCH (a:Person {id: $ID})-[:Knows*1..2]->(b:Person) RETURN count(*)");
    add("small write", "CREATE (:W {id: $ID, x: 1})", true);
    add("page_rank", "CALL page_rank('G') RETURN count(*)");
    {
        Connection c(db.get());
        must(c, "CALL PROJECT_GRAPH('G', ['Person'], ['Knows'])");
    }
    std::atomic<bool> lost{false}, stop{false};
    Clock::time_point lostAt;
    std::atomic<int64_t> nextId{90000000};
    for (auto& wp : workers) {
        auto* w = wp.get();
        w->thread = std::thread([&, w] {
            Connection c(db.get());
            std::mt19937_64 rng(std::hash<std::string>{}(w->name));
            while (!stop) {
                std::string q = w->statement;
                if (auto at = q.find("$ID"); at != std::string::npos) {
                    q.replace(at, 3, std::to_string(w->writes ? nextId++ : static_cast<int64_t>(rng() % 200000)));
                }
                const bool startedAfterLoss = lost;
                if (w->name == traced && w->laterFailures == 0) {
                    memaudit_trace_throws = 6; // the statement in flight when the loss comes
                }
                const auto t = Clock::now();
                auto o = run(c, q);
                memaudit_trace_throws = 0;
                const double ms = msSince(t);
                if (!lost) {
                    w->before++;
                    if (!o.ok && w->firstError.empty()) {
                        w->beforeError = o.text.substr(0, 120);
                    }
                    continue;
                }
                if (o.ok) {
                    w->laterSuccesses++;
                    continue;
                }
                const bool mentions = o.text.find("context of this process was lost") != std::string::npos;
                if (w->firstFailureMs < 0) {
                    w->firstFailureMs = msSince(lostAt);
                    w->firstError = o.text.substr(0, 160);
                } else if (startedAfterLoss) {
                    w->slowestLaterMs = std::max(w->slowestLaterMs, ms);
                }
                w->laterFailures++;
                w->mentionsLoss += mentions ? 1 : 0;
                if (!mentions && w->otherError.empty()) {
                    w->otherError = o.text.substr(0, 200);
                }
                if (w->laterFailures >= 50) {
                    return;
                }
            }
        });
    }
    Connection low(db.get());
    low.setQueryTimeout(5000);
    must(low, "CALL query_priority='LOW'");
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    lostAt = Clock::now();
    gpu::injectContextLoss(true);
    if (how == "dead" || how == "cuda") {
        gpu::injectCudaErrors(1000000000, 0);
    }
    if (how == "dead") {
        gpu::injectAllocationFailures(1000000000, 0);
    }
    memaudit_loss_injected = 1;
    lost = true;
    {
        std::atomic<bool> joined{false};
        std::thread dog([&] { watchdog("the statements after the loss", 30, joined); });
        dog.detach();
        for (auto& w : workers) {
            w->thread.join();
        }
        joined = true;
    }
    std::printf("mode=%s limit=%lu MiB: all %zu connections returned %.0f ms after the loss\n", how.c_str(), static_cast<unsigned long>(limit >> 20), workers.size(),
        msSince(lostAt));
    for (auto& w : workers) {
        std::printf("  %-13s before=%5ld | first failure %7.1f ms after the loss | then %ld failures (%ld name the lost context), %ld successes, slowest %.2f ms | %s%s%s\n",
            w->name.c_str(), static_cast<long>(w->before.load()), w->firstFailureMs, static_cast<long>(w->laterFailures), static_cast<long>(w->mentionsLoss),
            static_cast<long>(w->laterSuccesses), w->slowestLaterMs, w->firstError.substr(0, 90).c_str(), w->otherError.empty() ? "" : " | OTHER ERROR: ",
            w->otherError.c_str());
        if (!w->beforeError.empty()) {
            std::printf("      (failed before the loss too: %s)\n", w->beforeError.c_str());
        }
    }
    // A statement of low priority (set before the loss): it must not wait behind anything left over.
    {
        const auto t = Clock::now();
        auto o = run(low, "RETURN 1");
        std::printf("a LOW priority statement afterwards (timeout 5 s): %.1f ms: %s\n", msSince(t), o.text.substr(0, 120).c_str());
    }
    // Quiet window: nobody asks for anything. Who is still working?
    if (mark) {
        mark("until the quiet window", 0);
    }
    const auto before = threadTimes();
    std::this_thread::sleep_for(std::chrono::seconds(3));
    const auto after = threadTimes();
    if (mark) {
        mark("CUDA calls in a quiet window of 3 s after the loss", 1);
    }
    const long hz = sysconf(_SC_CLK_TCK);
    int busy = 0;
    for (const auto& [tid, t] : after) {
        const auto it = before.find(tid);
        const uint64_t ticks = t.ticks - (it == before.end() ? 0 : it->second.ticks);
        const uint64_t sys = t.systemTicks - (it == before.end() ? 0 : it->second.systemTicks);
        const double share = 100.0 * static_cast<double>(ticks) / static_cast<double>(hz) / 3.0;
        if (share >= 2.0) {
            busy++;
            std::printf("BUSY thread %d (%s): %.0f%% CPU in the quiet window, %.0f%% of it system time\n", tid, t.name.c_str(), share,
                ticks ? 100.0 * static_cast<double>(sys) / static_cast<double>(ticks) : 0.0);
            std::fflush(stdout);
            syscall(SYS_tgkill, getpid(), tid, SIGUSR2);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
    std::printf("quiet window: %zu threads, %d busy\n", after.size(), busy);
    {
        std::atomic<bool> closed{false};
        std::thread dog([&] { watchdog("closing the database", 30, closed); });
        dog.detach();
        const auto t = Clock::now();
        db.reset();
        closed = true;
        std::printf("database closed in %.1f ms\n", msSince(t));
    }
    gpu::injectCudaErrors(0, 0);
    gpu::injectAllocationFailures(0, 0);
    gpu::injectContextLoss(false);
    std::fflush(stdout);
    static std::atomic<bool> exited{false};
    std::thread([] { watchdog("process exit", 20, exited); }).detach();
    return 0;
}
