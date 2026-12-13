#pragma once

#include <cstdint>

namespace creekdb::main {

// CFG-01, CFG-20: the host worker threads of this process (the row work is on the GPU). The first
// value also sizes the file I/O pool libcudf reads and writes files with (kvikio's, through
// cudf::io::kvikio_integration::set_up_kvikio, which takes effect once per process); later
// changes are recorded but do not resize that pool.
void setHostThreads(uint64_t threads);
uint64_t hostThreads();

} // namespace creekdb::main
