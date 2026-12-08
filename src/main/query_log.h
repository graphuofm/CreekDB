#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

// OPS-04: the query history of a database and the slow-query log.
//
// History: the latest statements of every connection of the database, in memory (CALL QUERY_HISTORY(),
// CALL CLEAR_QUERY_HISTORY()). Its length is the setting query_history_size; texts are clipped to 2 KB.
//
// Slow-query log: statements that took at least slow_query_threshold_ms go to the JSON Lines file the
// setting slow_query_log names, kept like the issue ledger (common/dedup_log.h): a query shape is
// written once per power of two of its time (ids in <file>.seen), fields are clipped, and at
// CREEKDB_SLOW_QUERY_LOG_MAX_MB (16 by default) the file moves to <file>.1, replacing the older one. On
// disk it never takes more than twice that limit.
namespace creekdb::main {

struct QueryRecord {
    uint64_t id = 0;   // 1, 2, ... in this database's process
    std::string start; // UTC, ISO 8601 with milliseconds
    std::string query;
    std::string parameters;
    double totalMs = 0, compileMs = 0, executionMs = 0;
    uint64_t rows = 0;
    bool success = true;
    std::string error;
    bool slow = false;
};

class QueryLog {
public:
    static constexpr size_t MAX_TEXT = 2048;

    // Keeps the record (clipped) in the history, dropping the oldest past `historySize` (0 keeps none),
    // and appends a slow one to `slowLogPath` when that is not empty.
    void add(QueryRecord record, size_t historySize, const std::string& slowLogPath, const std::string& data);
    std::vector<QueryRecord> history() const;
    void clear();

private:
    mutable std::mutex mutex_;
    std::deque<QueryRecord> history_;
    uint64_t next_ = 1;
};

// The slow-query log's file writer; false when the record was not written (seen already, limit 0, or
// the file cannot be opened).
bool appendSlowQuery(const std::string& path, const QueryRecord& record, const std::string& data);

// Now in UTC with milliseconds, "2026-11-10T08:15:02.123Z".
std::string utcNowMs();

} // namespace creekdb::main
