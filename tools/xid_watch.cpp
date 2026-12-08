// Prints the GPU's critical errors (Xid) as they happen, one line each, with the time. Accounts without
// access to dmesg have no other way to see what stopped a kernel: 31 is a memory fault, 13 an exception in
// a kernel (a trap, a misaligned or illegal instruction), 43 the context stopped after one of those, 79 the GPU
// fell off the bus, 109 a context switch timed out. The event says nothing about which process it was.
//
//   build/release/tools/xid_watch [device] > xid.log &
//
// Leave it running while reproducing a failure such as cudaErrorLaunchFailure, then compare the times.
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace {

struct EventData {
    void* device;
    unsigned long long eventType;
    unsigned long long eventData; // the Xid
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};

constexpr unsigned long long XID_CRITICAL_ERROR = 8; // nvmlEventTypeXidCriticalError

template <typename F>
F symbol(void* library, const char* name) {
    auto* function = reinterpret_cast<F>(dlsym(library, name));
    if (!function) {
        std::fprintf(stderr, "xid_watch: no %s in libnvidia-ml\n", name);
        std::exit(2);
    }
    return function;
}

} // namespace

int main(int argc, char** argv) {
    void* nvml = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (!nvml) {
        std::fprintf(stderr, "xid_watch: %s\n", dlerror());
        return 2;
    }
    void* device = nullptr;
    void* events = nullptr;
    const unsigned index = argc > 1 ? static_cast<unsigned>(std::atoi(argv[1])) : 0;
    if (symbol<int (*)()>(nvml, "nvmlInit_v2")() != 0 ||
        symbol<int (*)(unsigned, void**)>(nvml, "nvmlDeviceGetHandleByIndex_v2")(index, &device) != 0 ||
        symbol<int (*)(void**)>(nvml, "nvmlEventSetCreate")(&events) != 0 ||
        symbol<int (*)(void*, unsigned long long, void*)>(nvml, "nvmlDeviceRegisterEvents")(device, XID_CRITICAL_ERROR, events) != 0) {
        std::fprintf(stderr, "xid_watch: NVML refused the event registration\n");
        return 2;
    }
    auto wait = symbol<int (*)(void*, EventData*, unsigned)>(nvml, "nvmlEventSetWait_v2");
    for (;;) {
        EventData data{};
        if (wait(events, &data, 1000) == 0) {
            const std::time_t now = std::time(nullptr);
            char stamp[32];
            std::strftime(stamp, sizeof(stamp), "%F %T", std::localtime(&now));
            std::printf("%s xid %llu\n", stamp, data.eventData);
            std::fflush(stdout);
        }
    }
}
