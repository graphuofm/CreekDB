#pragma once

#include <cstdint>

namespace creekdb::main {

// CFG-01, CFG-20: the host worker threads of this process, i.e. the file I/O pool libcudf reads
// and writes files with (the row work is on the GPU). The pool is process-wide; a change waits
// for the file reads in flight.
void setHostThreads(uint64_t threads);
uint64_t hostThreads();

} // namespace creekdb::main
