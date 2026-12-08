#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <cudf/table/table.hpp>

#include "common/cudf_types.h"
#include "creekdb/creekdb.h"

namespace creekdb::main {

// One operator of an executed plan, for PROFILE consumers (testing tools store these next to
// the reference engine's profile).
struct OperatorProfile {
    int id = 0;
    int depth = 0; // 0 = root
    std::string name;
    std::string details;
    std::string device;
    double estimatedRows = -1;
    uint64_t rows = 0;
    uint64_t chunks = 0;
    double inclusiveMs = 0;
    double selfMs = 0;
    uint64_t memoryAfter = 0;
    uint64_t memoryPeak = 0;
    uint64_t rowsIn = 0;
    uint64_t transferBytes = 0; // moved by this operator itself
    // The planner's estimate (PL-40, PL-61).
    double estimatedBytes = -1;
    double estimatedKernels = -1;
    double estimatedTransferBytes = -1;
    double estimatedMs = -1;
    // Device time between CUDA events around the operator's calls; includes its children.
    double deviceMs = 0;
    // Bytes copied between host and device during the operator's calls; includes its children.
    uint64_t bytesMoved = 0;
    // Pipeline the operator belongs to (EE-20): a sink ends one, its input starts another.
    int pipeline = 0;
};

} // namespace creekdb::main
namespace creekdb::storage {
class TimeZone;
}
namespace creekdb::main {

class QueryResultImpl {
public:
    static std::unique_ptr<QueryResultImpl> failure(std::string message);
    // Takes the device result (names and types from the chunk).
    static std::unique_ptr<QueryResultImpl> fromChunk(Chunk chunk);

    bool success = true;
    std::string errorMessage;
    std::vector<std::string> names;
    std::vector<LogicalType> types;
    std::unique_ptr<cudf::table> device;
    double compileMs = 0;
    double executionMs = 0;
    // compileMs split up.
    double parseMs = 0, bindMs = 0, planMs = 0;
    std::unique_ptr<QueryResult> next;
    // Plan text of EXPLAIN / PROFILE statements, and the per-operator counters of the last run.
    std::string planText;
    std::vector<OperatorProfile> profile;
    // Batched execution: parameter sets (q) that failed on their own, with their errors. Their
    // rows are absent; the other sets' rows are complete.
    std::map<int64_t, std::string> batchErrors;
    // Batched execution: parameter sets run one by one after the batch failed (KERN-O8: none after a
    // timeout or interrupt).
    size_t batchSetsRerun = 0;
    // A batched execution stopped by interrupt() or its timeout (not by an error of its own).
    bool stopped = false;

    uint64_t numRows() const;
    const Value& value(uint64_t row, uint64_t column) const;
    std::string toString() const;
    std::unique_ptr<cudf::table> releaseDevice();
    // CW-01: a result computed on the host (the CPU write path's RETURN), one vector per column of
    // `names`; the device table is made from it when someone asks for one (deviceTable, releaseDevice).
    void setHostColumns(std::vector<std::vector<Value>> columns);
    // `device`, made from the host columns first when the result has only those.
    const std::unique_ptr<cudf::table>& deviceTable();
    // The device table for a reader outside the engine (zero-copy export, Arrow, Python): the
    // bytes under NULLs are zeroed first, once (G-10).
    const std::unique_ptr<cudf::table>& exportTable();

    // Rows per block of the host copy: getValue copies only the block of its column.
    static constexpr uint64_t HOST_BLOCK_ROWS = 1 << 16;
    // Blocks copied to the host so far (AP-02: nothing before the first getValue).
    size_t hostBlocksCopied() const { return host_.size(); }

private:
    const std::vector<Value>& hostBlock(uint64_t column, uint64_t block) const;
public:
    // Session time zone the values print in (TD-10); null = UTC.
    std::shared_ptr<const storage::TimeZone> displayZone;
private:
    // Host copies made on demand, by (column, block of HOST_BLOCK_ROWS rows).
    mutable std::map<std::pair<uint64_t, uint64_t>, std::vector<Value>> host_;
    bool released_ = false;
    bool scrubbed_ = false; // exportTable ran
    std::optional<uint64_t> hostRows_;
    std::vector<std::vector<Value>> hostColumns_;
};

} // namespace creekdb::main
