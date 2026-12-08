#pragma once

#include <pthread.h>

#include <cstdio>

namespace creekdb {

// Names the calling thread (audit m-5): every thread the engine starts carries one, so that a thread seen in top -H,
// /proc/<pid>/task/*/comm or a debugger says what it is. At most 15 characters, as the kernel keeps; `index` >= 0 is
// appended for the workers of a pool. Names in use: creek-merge (CPU writes into the GPU columns), creek-prefetch
// (chunk loads ahead of a scan), creek-gpuwatch (NVML events), creek-morsel-N (MorselDriver workers), creek-async
// (Connection::queryAsync), creek-replay-N (workload replay), creek-trim (idle device memory). Spilling has no thread
// of its own. Threads that make CUDA calls are gpu::Thread (common/gpu_thread.h), which names them before anything
// else runs. A second thread with one of these names is one a library started from that thread (it inherits the
// name): seen with the CUDA runtime while a thread cannot finish exiting (gpu.h, drainThreadStream).
inline void nameThisThread(const char* name, int index = -1) {
    char text[16];
    if (index >= 0) {
        std::snprintf(text, sizeof(text), "%s-%d", name, index);
    } else {
        std::snprintf(text, sizeof(text), "%s", name);
    }
    pthread_setname_np(pthread_self(), text);
}

} // namespace creekdb
