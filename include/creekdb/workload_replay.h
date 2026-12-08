#pragma once

// PL-54: replays a log of (arrival time, statement, parameters) against a database and reports the
// latency of every request, for latency / throughput curves with and without cross-query batching
// (BM-40). Open loop: a request's latency counts from its arrival time, whether or not a connection
// was free for it, until its rows are on the host.
//
// Log format, one request per line, tab separated:
//   <arrival ms> TAB <statement> TAB <name=value> TAB <name=value> ...
// Values: integers, decimals, true, false, null, or 'text'. In a statement \t and \n stand for a
// tab and a newline. Lines starting with # and empty lines are skipped.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "creekdb/creekdb.h"

namespace creekdb {

struct ReplayEntry {
    double arrivalMs = 0;
    std::string statement;
    Parameters parameters;
};

struct ReplayOptions {
    // Requests in flight at most: each waits on its own connection, so it also bounds the batches.
    size_t connections = 64;
    // Arrival times are divided by this.
    double speed = 1;
    // Settings of the connections (0: no cross-query batching).
    int64_t batchWindowMs = 0;
    int64_t maxBatch = 65536;
    // Called from the worker with each request's result, after its latency was taken; for checking
    // the answers. It holds up that worker, so a run with it set is not a measurement.
    std::function<void(size_t request, QueryResult& result)> onResult;
};

struct ReplayRequest {
    double arrivalMs = 0;
    double latencyMs = 0;
    uint64_t rows = 0;
    bool success = false;
    std::string error;
};

struct ReplayReport {
    std::vector<ReplayRequest> requests; // in log order
    uint64_t failed = 0;
    double durationMs = 0;
    double throughput = 0; // requests per second
    double meanMs = 0, p50Ms = 0, p90Ms = 0, p99Ms = 0, maxMs = 0;
    uint64_t batches = 0;      // batches the scheduler formed during the replay
    uint64_t largestBatch = 0; // over the database's lifetime
    std::string toString() const;
};

// Throws RuntimeException for a file that cannot be read or a malformed line.
std::vector<ReplayEntry> readWorkloadLog(const std::string& path);
ReplayReport replayWorkload(Database& database, const std::vector<ReplayEntry>& entries,
    const ReplayOptions& options = {});

} // namespace creekdb
