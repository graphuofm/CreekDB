// What else is happening on this GPU, for the message of a lost context. A context can end without any fault of
// ours: on a shared GPU, another process's fault can end it (cudaErrorLaunchFailure). NVML gives this without root or dmesg; without NVML the answer is empty.
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "common/gpu.h"
#include "common/log.h"
#include "common/thread_name.h"

namespace creekdb::gpu {

namespace {

// Layouts of nvml.h.
struct EventData {
    void* device;
    unsigned long long eventType;
    unsigned long long eventData; // the Xid
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};
struct ProcessInfo {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};
constexpr unsigned long long XID_CRITICAL_ERROR = 8; // nvmlEventTypeXidCriticalError
constexpr int NVML_TIMEOUT = 10;                     // NVML_ERROR_TIMEOUT: no event within the wait
constexpr int MAX_WAIT_FAILURES = 5;
constexpr auto WAIT_FAILURE_PAUSE = std::chrono::seconds(1);
constexpr size_t MAX_EVENTS = 256;
constexpr auto XID_WINDOW = std::chrono::seconds(60);

using Clock = std::chrono::steady_clock;

std::mutex eventsMutex;
std::deque<std::pair<Clock::time_point, unsigned long long>> events;
std::once_flag watchFlag;
// Set by the watching thread, read by whoever reports a lost context.
std::atomic<void*> nvml{nullptr};
std::atomic<void*> watchedDevice{nullptr};

template <typename F>
F symbol(const char* name) {
    void* library = nvml.load();
    return library ? reinterpret_cast<F>(dlsym(library, name)) : nullptr;
}

bool openDevice(int device) {
    nvml = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    const auto init = symbol<int (*)()>("nvmlInit_v2");
    const auto handle = symbol<int (*)(unsigned, void**)>("nvmlDeviceGetHandleByIndex_v2");
    void* found = nullptr;
    if (!init || !handle || init() != 0 || handle(static_cast<unsigned>(device), &found) != 0) {
        return false;
    }
    watchedDevice = found;
    return true;
}

void watch() {
    const auto create = symbol<int (*)(void**)>("nvmlEventSetCreate");
    const auto subscribe = symbol<int (*)(void*, unsigned long long, void*)>("nvmlDeviceRegisterEvents");
    const auto wait = symbol<int (*)(void*, EventData*, unsigned)>("nvmlEventSetWait_v2");
    void* set = nullptr;
    if (!create || !subscribe || !wait || create(&set) != 0 || subscribe(watchedDevice.load(), XID_CRITICAL_ERROR, set) != 0) {
        return;
    }
    int failures = 0;
    for (;;) {
        EventData data{};
        const int status = wait(set, &data, 1000);
        if (status == 0) {
            failures = 0;
            std::lock_guard lock(eventsMutex);
            events.emplace_back(Clock::now(), data.eventData);
            if (events.size() > MAX_EVENTS) {
                events.pop_front();
            }
        } else if (status == NVML_TIMEOUT) {
            failures = 0;
        } else {
            // Audit C-3: a wait that fails returns at once (the device is lost, the driver is being reloaded), and a
            // loop over it is a thread at 100% CPU in driver calls. A pause after each failure, and after a few in a
            // row the watch ends: a lost context then reports the other processes only.
            if (++failures >= MAX_WAIT_FAILURES) {
                CREEKDB_LOG(Warn, "gpu", "watching the GPU's error events stopped: NVML failed " + std::to_string(failures) +
                                          " times in a row, last with code " + std::to_string(status));
                return;
            }
            std::this_thread::sleep_for(WAIT_FAILURE_PAUSE);
        }
    }
}

std::string recentXids() {
    std::map<unsigned long long, int> counts;
    {
        std::lock_guard lock(eventsMutex);
        const auto since = Clock::now() - XID_WINDOW;
        for (const auto& [at, xid] : events) {
            if (at >= since) {
                counts[xid]++;
            }
        }
    }
    std::string text;
    for (const auto& [xid, count] : counts) {
        text += (text.empty() ? "" : ", ") + std::string("Xid ") + std::to_string(xid) + " x " + std::to_string(count);
    }
    return text;
}

std::string otherProcesses() {
    const auto running = symbol<int (*)(void*, unsigned*, ProcessInfo*)>("nvmlDeviceGetComputeRunningProcesses_v3");
    const auto nameOf = symbol<int (*)(unsigned, char*, unsigned)>("nvmlSystemGetProcessName");
    void* device = watchedDevice.load();
    if (!running || !device) {
        return "";
    }
    unsigned count = 64;
    std::vector<ProcessInfo> list(count);
    if (running(device, &count, list.data()) != 0) {
        return "";
    }
    list.resize(std::min<size_t>(count, list.size()));
    std::string text;
    int others = 0;
    for (const auto& p : list) {
        if (p.pid == static_cast<unsigned>(getpid())) {
            continue;
        }
        others++;
        if (others <= 8) {
            char name[256] = "?";
            if (nameOf) {
                nameOf(p.pid, name, sizeof(name));
            }
            const std::string path = name;
            text += (text.empty() ? "" : ", ") + std::to_string(p.pid) + " " + path.substr(path.rfind('/') + 1);
        }
    }
    return others == 0 ? "" : std::to_string(others) + " other processes use it (" + text + ")";
}

} // namespace

void startGpuWatch(int device) {
    std::call_once(watchFlag, [device] {
        // On its own thread: opening NVML takes time that opening a database should not wait for.
        std::thread([device] {
            nameThisThread("creek-gpuwatch");
            if (openDevice(device)) {
                watch();
            }
        }).detach();
    });
}

std::string gpuNeighbours() {
    // An Xid reaches NVML shortly after the error that the caller has just seen.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    std::string text;
    const auto xids = recentXids();
    if (!xids.empty()) {
        text = "Errors on this GPU in the last minute, from any process: " + xids + ".";
    }
    const auto others = otherProcesses();
    if (!others.empty()) {
        text += (text.empty() ? "" : " ") + std::string("On this GPU ") + others + ".";
    }
    return text;
}

} // namespace creekdb::gpu
