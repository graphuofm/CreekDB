#include "main/host_threads.h"

#include <kvikio/defaults.hpp>

namespace creekdb::main {

void setHostThreads(uint64_t threads) {
    if (threads > 0 && kvikio::defaults::thread_pool_nthreads() != threads) {
        kvikio::defaults::set_thread_pool_nthreads(static_cast<unsigned int>(threads));
    }
}

uint64_t hostThreads() {
    return kvikio::defaults::thread_pool_nthreads();
}

} // namespace creekdb::main
