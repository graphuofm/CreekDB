// CUDA calls of a process, by CUPTI: launches, waits, copies and allocations do not depend on what
// else runs on the GPU, the times do. Sees libcudf and RMM too, which link cudart statically.
// tools/cupti_count/run.sh builds and runs it; benchmark/small_query calls cupti_mark.
//
// A "wait" is a stream sync or a device-to-host read that finds work issued since the last wait:
// on a shared GPU each one is a turn of the scheduler. Launches inside a batch cost about 1 us.
//
//   cupti_mark(label, verbosity)  prints what happened since the last mark (1: per call, 2: + driver)
//   CUPTI_LOG=1 / CUPTI_LOG=w     also print every launch, copy and sync / only the waits, in order,
//                                 with the calls they came from
#include <cupti.h>
#include <cuda.h>
#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct Stat {
    uint64_t count = 0, ns = 0, bytes = 0;
};
struct Totals {
    uint64_t launches = 0, waits = 0, waitNs = 0, syncs = 0, copies = 0, deviceToHost = 0, bytes = 0, allocs = 0, frees = 0;
};

std::mutex mutex;
std::map<std::string, Stat> calls, lastCalls;
std::map<std::string, Stat> kernels, lastKernels;
Totals totals, lastTotals;
bool pending = false; // work issued since the last wait
uint64_t lastMark = 0;
bool logging = false, logWaitsOnly = false;
std::vector<std::string> logLines;
thread_local uint64_t enter[16];
thread_local int depth = 0;

uint64_t nowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string demangled(const char* s) {
    if (!s) {
        return "?";
    }
    int status = 0;
    char* d = abi::__cxa_demangle(s, nullptr, nullptr, &status);
    std::string r = status == 0 && d ? d : s;
    free(d);
    return r.size() > 110 ? r.substr(0, 110) + "..." : r;
}

// Named frames of libcudf and libcreekdb, innermost first.
std::string callers() {
    void* frames[48];
    const int n = backtrace(frames, 48);
    std::string out;
    int shown = 0;
    for (int i = 0; i < n && shown < 9; i++) {
        Dl_info info;
        if (!dladdr(frames[i], &info) || !info.dli_sname) {
            continue;
        }
        std::string name = demangled(info.dli_sname);
        if (name.rfind("cudf::", 0) != 0 && name.rfind("creekdb::", 0) != 0 && name.find("thrust") == std::string::npos) {
            continue;
        }
        name = name.substr(0, name.find('('));
        for (const char* prefix : {"creekdb::", "cudf::detail::", "cudf::", "processor::", "storage::", "graph::"}) {
            for (auto p = name.find(prefix); p != std::string::npos; p = name.find(prefix)) {
                name.erase(p, strlen(prefix));
            }
        }
        out += (out.empty() ? "" : " < ") + name.substr(0, 32);
        shown++;
    }
    return out;
}

// Size and direction of a copy; kind -1: not a copy.
void copyParams(CUpti_CallbackId id, const void* params, uint64_t& bytes, int& kind) {
#define COPY_CALL(name)                                                                             \
    if (id == CUPTI_RUNTIME_TRACE_CBID_##name) {                                                    \
        bytes = static_cast<const name##_params*>(params)->count;                                   \
        kind = static_cast<const name##_params*>(params)->kind;                                     \
        return;                                                                                     \
    }
    COPY_CALL(cudaMemcpyAsync_ptsz_v7000)
    COPY_CALL(cudaMemcpy_ptds_v7000)
    COPY_CALL(cudaMemcpyAsync_v3020)
    COPY_CALL(cudaMemcpy_v3020)
#undef COPY_CALL
}

void CUPTIAPI onCall(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
    const auto* info = static_cast<const CUpti_CallbackData*>(data);
    if (info->callbackSite == CUPTI_API_ENTER) {
        if (depth < 16) {
            enter[depth] = nowNs();
        }
        depth++;
        return;
    }
    depth--;
    const uint64_t ns = depth >= 0 && depth < 16 ? nowNs() - enter[depth] : 0;
    const bool runtime = domain == CUPTI_CB_DOMAIN_RUNTIME_API;
    const char* fn = info->functionName ? info->functionName : "?";
    const bool isLaunch = runtime && strstr(fn, "cudaLaunchKernel");
    const bool isSync = runtime && (strstr(fn, "cudaStreamSynchronize") || strstr(fn, "cudaDeviceSynchronize"));
    uint64_t bytes = 0;
    int kind = -1;
    if (runtime) {
        copyParams(id, info->functionParams, bytes, kind);
    }
    std::string line;
    bool isWait = false;
    {
        std::lock_guard lock(mutex);
        isWait = pending && (isSync || kind == cudaMemcpyDeviceToHost);
    }
    if (logging && runtime && (isLaunch || isSync || kind >= 0) && (!logWaitsOnly || isWait)) {
        char head[120];
        std::snprintf(head, sizeof(head), "%-24s %8.1f us %6lu  ", fn, ns / 1e3, static_cast<unsigned long>(bytes));
        line = head;
        if (isLaunch && info->symbolName) {
            line += "[" + demangled(info->symbolName).substr(0, 60) + "] ";
        }
        line += callers();
    }
    std::lock_guard lock(mutex);
    if (runtime) {
        if (isLaunch) {
            totals.launches++;
            pending = true;
            auto& k = kernels[demangled(info->symbolName)];
            k.count++;
            k.ns += ns;
        }
        if (strstr(fn, "cudaMemset")) {
            pending = true;
        }
        if (kind >= 0) {
            totals.copies++;
            totals.bytes += bytes;
            if (kind == cudaMemcpyDeviceToHost) {
                totals.deviceToHost++;
            } else {
                pending = true;
            }
        }
        if (isSync) {
            totals.syncs++;
        }
        if (isWait) {
            totals.waits++;
            totals.waitNs += ns;
            pending = false;
        }
        if (strstr(fn, "cudaMallocFromPoolAsync") || strstr(fn, "cudaMallocAsync")) {
            totals.allocs++;
        }
        if (strstr(fn, "cudaFreeAsync")) {
            totals.frees++;
        }
    }
    auto& call = calls[std::string(runtime ? "rt:" : "drv:") + fn];
    call.count++;
    call.ns += ns;
    call.bytes += bytes;
    if (!line.empty()) {
        logLines.push_back(std::move(line));
    }
}

} // namespace

extern "C" __attribute__((visibility("default"))) void cupti_mark(const char* label, int verbosity) {
    std::lock_guard lock(mutex);
    const double wall = (nowNs() - lastMark) / 1e6;
    const Totals& t = totals;
    const Totals& o = lastTotals;
    std::fprintf(stderr, "\n=== %s  wall=%.3f ms | launches=%lu waits=%lu (%.3f ms) syncs=%lu copies=%lu (d2h %lu, %lu B) allocs=%lu frees=%lu\n",
        label, wall, t.launches - o.launches, t.waits - o.waits, (t.waitNs - o.waitNs) / 1e6, t.syncs - o.syncs,
        t.copies - o.copies, t.deviceToHost - o.deviceToHost, t.bytes - o.bytes, t.allocs - o.allocs, t.frees - o.frees);
    lastTotals = totals;
    if (verbosity > 0) {
        std::vector<std::pair<std::string, Stat>> sorted;
        for (const auto& [name, s] : calls) {
            const auto& before = lastCalls[name];
            if (s.count > before.count) {
                sorted.push_back({name, {s.count - before.count, s.ns - before.ns, s.bytes - before.bytes}});
            }
        }
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
        for (const auto& [name, s] : sorted) {
            if (name.rfind("rt:", 0) == 0 || verbosity > 1) {
                std::fprintf(stderr, "  %-46s n=%-6lu t=%10.3f ms bytes=%lu\n", name.c_str(), s.count, s.ns / 1e6, s.bytes);
            }
        }
        for (const auto& [name, s] : kernels) {
            const auto& before = lastKernels[name];
            if (s.count > before.count) {
                std::fprintf(stderr, "  K %-110s n=%lu t=%.3f ms\n", name.c_str(), s.count - before.count, (s.ns - before.ns) / 1e6);
            }
        }
        for (const auto& l : logLines) {
            std::fprintf(stderr, "  %s\n", l.c_str());
        }
    }
    logLines.clear();
    lastCalls = calls;
    lastKernels = kernels;
    lastMark = nowNs();
}

// Called by the CUDA driver for the library named in CUDA_INJECTION64_PATH.
extern "C" __attribute__((visibility("default"))) int InitializeInjection() {
    CUpti_SubscriberHandle subscriber;
    const auto result = cuptiSubscribe(&subscriber, reinterpret_cast<CUpti_CallbackFunc>(onCall), nullptr);
    if (result != CUPTI_SUCCESS) {
        const char* text = nullptr;
        cuptiGetResultString(result, &text);
        std::fprintf(stderr, "cupti_count: %s\n", text);
        return 0;
    }
    cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
    cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API);
    lastMark = nowNs();
    const char* log = std::getenv("CUPTI_LOG");
    logging = log != nullptr;
    logWaitsOnly = log && log[0] == 'w';
    return 1;
}
