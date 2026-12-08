#pragma once

#include <memory>
#include <string>
#include <vector>

#include "e2e_file.h"
#include "creekdb/creekdb.h"
#include "result.h"

// Our engine through its client API, for the e2e runner, difftest and the benchmarks. Built only
// with -DCREEKDB_ENGINE_TESTS=ON (it needs Database and Connection to be implemented).
namespace creekdb::check {

// Device memory a test process may use (the GPU is shared): 1 GiB unless CREEKDB_TEST_GPU_MEMORY
// (bytes) says otherwise; capped at 2 GiB.
uint64_t testGpuMemoryLimit();

class CreekdbSession {
public:
    // `path` empty: in-memory database; otherwise a database directory (created if missing).
    explicit CreekdbSession(std::string path, uint64_t gpuMemoryLimit = testGpuMemoryLimit());
    ~CreekdbSession();

    ResultTable query(const std::string& statement);
    ResultTable execute(const std::string& statement, const ParameterMap& parameters);
    ResultTable executeBatch(const std::string& statement, const std::vector<ParameterMap>& sets);
    // Closes and reopens the same directory (on-disk sessions only).
    void reopen();

    Connection& connection() { return *connection_; }
    const std::string& path() const { return path_; }

private:
    void open();

    std::string path_;
    uint64_t gpuMemoryLimit_;
    std::unique_ptr<Database> database_;
    std::unique_ptr<Connection> connection_;
};

// Converts a result of the client API (all rows are copied to the host).
ResultTable toResultTable(QueryResult& result);

} // namespace creekdb::check
