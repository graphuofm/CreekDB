#pragma once

namespace creekdb::storage::test {

// Enqueues a kernel on this thread's stream that runs for about `millis` milliseconds; returns at once.
void keepGpuBusy(int millis);

} // namespace creekdb::storage::test
