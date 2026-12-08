#include "common/limits.h"

#include <pthread.h>

#include <cstdint>
#include <string>

#include "creekdb/exception.h"

namespace creekdb::limits {

namespace {

// Lowest address this thread may still use, with the reserve taken off; 0 when unknown.
uintptr_t stackFloor() {
    constexpr size_t RESERVE = 256 * 1024;
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) != 0) {
        return 0;
    }
    void* low = nullptr;
    size_t size = 0;
    const int rc = pthread_attr_getstack(&attr, &low, &size);
    pthread_attr_destroy(&attr);
    if (rc != 0 || low == nullptr || size <= 2 * RESERVE) {
        return 0;
    }
    return reinterpret_cast<uintptr_t>(low) + RESERVE;
}

} // namespace

void checkStack(const char* what) {
    thread_local const uintptr_t floor = stackFloor();
    char here;
    if (floor != 0 && reinterpret_cast<uintptr_t>(&here) < floor) {
        throw RuntimeException(std::string(what) + " is nested too deeply.");
    }
}

} // namespace creekdb::limits
