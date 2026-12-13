#include "main/host_threads.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>

#include <cudf/io/config_utils.hpp>

namespace creekdb::main {

namespace {
std::atomic<uint64_t> threads{1};
std::once_flag ioPoolSized;
} // namespace

void setHostThreads(uint64_t n) {
    if (n == 0) {
        return;
    }
    threads = n;
    // libcudf reads and writes files through kvikio's thread pool, sized by set_up_kvikio. libcudf
    // calls it itself before its first file access, and only the first call counts (checked with
    // libcudf 26.10: later calls change nothing). So the value set when the first database opens
    // sizes the pool; later changes are recorded here only.
    std::call_once(ioPoolSized, [n] {
        cudf::io::kvikio_integration::set_up_kvikio(
            static_cast<uint32_t>(std::min<uint64_t>(n, std::numeric_limits<uint32_t>::max())));
    });
}

uint64_t hostThreads() {
    return threads;
}

} // namespace creekdb::main
