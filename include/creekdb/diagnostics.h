#pragma once

// AP-23: logging and the issue ledger. Both belong to the process, not to a database. The warning
// table is per connection: CALL SHOW_WARNINGS() RETURN * and CALL CLEAR_WARNINGS(). See
// docs/configuration.md for how these fit with settings and environment variables.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace creekdb {

// Not DEBUG, ERROR: programs often define those as macros.
enum class LogLevel : uint8_t { Trace = 0, Debug = 1, Info = 2, Warn = 3, Error = 4, Off = 5 };

// The default is Warn, or CREEKDB_LOG_LEVEL (trace, debug, info, warn, error, off) when set. Also:
// CALL log_level = 'debug' from any connection.
void setLogLevel(LogLevel level);
LogLevel getLogLevel();
const char* logLevelName(LogLevel level);
// Accepts the names above in any case; false for anything else.
bool parseLogLevel(std::string_view text, LogLevel& level);

// Where log messages go; the default prints "[creekdb WARN storage] message" to stderr. Called from
// any engine thread, never for two messages at once. Empty restores the default.
using LogSink = std::function<void(LogLevel level, const std::string& component, const std::string& message)>;
void setLogSink(LogSink sink);

// The issue ledger: what the engine thinks a developer should look at. Kinds are "cpu_fallback" (rows
// of a query were processed on the CPU), "cardinality_error" (a plan's estimate was off by more than
// 10x), and "gpu_slower", "result_mismatch" from the differential test tools.
struct IssueRecord {
    std::string time; // UTC, 2026-11-02T23:00:00Z
    std::string kind;
    std::string where;
    std::string reason;
    std::string query;
    std::string parameters;
    std::string data; // the database, and the dataset tag of CREEKDB_LEDGER_DATA when set
    std::vector<std::pair<std::string, std::string>> detail;
};

// Most recent issues of this process, oldest first; at most the last 1024. Also CALL SHOW_ISSUES()
// RETURN * (columns time, kind, location, reason, query, parameters, data) and CALL CLEAR_ISSUES() from
// any connection.
std::vector<IssueRecord> recentIssues();
void clearRecentIssues();
// Called for each issue as it is recorded, on the thread that found it; keep it short. Empty removes it.
void setIssueHandler(std::function<void(const IssueRecord&)> handler);
// Also append issues to this file as JSON lines (the format of scripts/issues.sh). An empty path falls
// back to CREEKDB_ISSUE_LEDGER; when that is not set either, no file is written.
void setIssueLedgerPath(const std::string& path);
std::string getIssueLedgerPath();

// True once the process's GPU context is lost (a fault of one of its kernels, or of another process on the same
// GPU). Every statement then fails at once with gpuContextLostReason(); committed data is safe on disk, and the
// process has to be restarted to work again. A thread that ran statements can still be joined, and exit() and
// _Exit() end the process; see docs/api.md, "When the GPU context is lost".
bool gpuContextLost();
std::string gpuContextLostReason();

} // namespace creekdb
