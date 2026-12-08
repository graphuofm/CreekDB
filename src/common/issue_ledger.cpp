#include "common/issue_ledger.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <functional>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>

#include "common/dedup_log.h"
#include "common/log.h"
#include "creekdb/diagnostics.h"

namespace creekdb::ledger {

namespace {
thread_local std::string currentQuery;
thread_local std::string currentParameters;
thread_local std::string currentData;

// AP-23: what the public interface (creekdb/diagnostics.h) reads and sets.
constexpr size_t RECENT_ISSUES = 1024;
std::mutex publicMutex;
std::deque<IssueRecord>& recent() {
    static std::deque<IssueRecord> issues;
    return issues;
}
std::function<void(const IssueRecord&)>& handler() {
    static std::function<void(const IssueRecord&)> h;
    return h;
}
std::string& pathOverride() {
    static std::string path;
    return path;
}

std::string ledgerPath() {
    {
        std::lock_guard lock(publicMutex);
        if (!pathOverride().empty()) {
            return pathOverride();
        }
    }
    const char* path = std::getenv("CREEKDB_ISSUE_LEDGER");
    return path ? path : "";
}

void appendField(std::string& out, const char* name, const std::string& value) {
    out += ",\"";
    out += name;
    out += "\":";
    dedup::appendJsonString(out, value);
}

std::string utcNow() {
    auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

// Which test or tool produced the entry (test runners set CREEKDB_LEDGER_SOURCE).
std::string source() {
    const char* test = std::getenv("CREEKDB_LEDGER_SOURCE");
    return test ? test : "";
}

// The program, which also tells which checkout (module worktree) it was built from.
std::string binary() {
    char buf[512];
    auto n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    return n > 0 ? std::string(buf, n) : "";
}

// The file keeps what is worth reading: one short entry per issue, and it stops growing at a limit.
constexpr size_t MAX_TEXT = 2048;   // query, parameters, data
constexpr size_t MAX_DETAIL = 4096; // one detail value, such as a plan
constexpr int64_t DEFAULT_MAX_MB = 256;

bool ledgerFull(const std::string& path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && st.st_size >= dedup::limitBytes("CREEKDB_LEDGER_MAX_MB", DEFAULT_MAX_MB);
}

// Each result mismatch and timing is its own statement; the other two repeat by shape.
uint64_t issueId(const Issue& issue, const char* kind) {
    const bool byShape = issue.kind == IssueKind::CARDINALITY_ERROR || issue.kind == IssueKind::CPU_FALLBACK;
    using dedup::shapeOf;
    const std::string text = std::string(kind) + "|" + (byShape ? shapeOf(issue.where) : issue.where) + "|" +
                             (byShape ? shapeOf(issue.query) : issue.query);
    return dedup::fnv1a(text);
}

} // namespace

const char* issueKindName(IssueKind kind) {
    switch (kind) {
    case IssueKind::CPU_FALLBACK: return "cpu_fallback";
    case IssueKind::GPU_SLOWER: return "gpu_slower";
    case IssueKind::CARDINALITY_ERROR: return "cardinality_error";
    case IssueKind::RESULT_MISMATCH: return "result_mismatch";
    }
    return "unknown";
}

bool enabled() {
    return true; // the in-memory list always records
}

void record(Issue issue) {
    if (issue.query.empty()) {
        issue.query = currentQuery;
        if (issue.parameters.empty()) {
            issue.parameters = currentParameters;
        }
    }
    if (issue.data.empty()) {
        issue.data = currentData;
    }
    const std::string time = utcNow();
    IssueRecord entry{time, issueKindName(issue.kind), issue.where, issue.reason, issue.query, issue.parameters,
        issue.data, issue.detail};
    CREEKDB_LOG(Debug, "ledger", entry.kind + " at " + entry.where + ": " + entry.reason);
    std::function<void(const IssueRecord&)> callback;
    {
        std::lock_guard lock(publicMutex);
        recent().push_back(entry);
        if (recent().size() > RECENT_ISSUES) {
            recent().pop_front();
        }
        callback = handler();
    }
    if (callback) {
        try {
            callback(entry);
        } catch (...) {
            // A handler's failure must not change what the engine does.
        }
    }
    const std::string path = ledgerPath();
    if (path.empty() || ledgerFull(path) || !dedup::firstTime(path, issueId(issue, issueKindName(issue.kind)))) {
        return;
    }
    std::string line = "{\"time\":";
    dedup::appendJsonString(line, time);
    appendField(line, "kind", issueKindName(issue.kind));
    appendField(line, "where", issue.where);
    appendField(line, "reason", issue.reason);
    appendField(line, "query", dedup::clipped(issue.query, MAX_TEXT));
    appendField(line, "parameters", dedup::clipped(issue.parameters, MAX_TEXT));
    appendField(line, "data", dedup::clipped(issue.data, MAX_TEXT));
    line += ",\"detail\":{";
    for (size_t i = 0; i < issue.detail.size(); i++) {
        if (i) {
            line += ',';
        }
        dedup::appendJsonString(line, issue.detail[i].first);
        line += ':';
        dedup::appendJsonString(line, dedup::clipped(issue.detail[i].second, MAX_DETAIL));
    }
    line += '}';
    appendField(line, "source", source());
    appendField(line, "binary", binary());
    line += "}\n";
    // Many test processes append concurrently: one locked write per entry.
    dedup::appendLine(path, line);
}

void cpuFallback(std::string where, std::string reason,
    std::vector<std::pair<std::string, std::string>> detail) {
    record(Issue{IssueKind::CPU_FALLBACK, std::move(where), std::move(reason), "", "", "",
        std::move(detail)});
}

QueryScope::QueryScope(std::string query, std::string parameters, std::string databasePath)
    : previousQuery_(std::move(currentQuery)), previousParameters_(std::move(currentParameters)),
      previousData_(std::move(currentData)) {
    currentQuery = std::move(query);
    currentParameters = std::move(parameters);
    const char* tag = std::getenv("CREEKDB_LEDGER_DATA");
    currentData = (tag && *tag ? std::string(tag) + " | " : std::string()) +
                  (databasePath.empty() ? std::string(":memory:") : databasePath);
}

QueryContext currentQueryContext() {
    return {currentQuery, currentParameters, currentData};
}

QueryScope::QueryScope(QueryContext context)
    : previousQuery_(std::move(currentQuery)), previousParameters_(std::move(currentParameters)),
      previousData_(std::move(currentData)) {
    currentQuery = std::move(context.query);
    currentParameters = std::move(context.parameters);
    currentData = std::move(context.data);
}

QueryScope::~QueryScope() {
    currentQuery = std::move(previousQuery_);
    currentParameters = std::move(previousParameters_);
    currentData = std::move(previousData_);
}

} // namespace creekdb::ledger

namespace creekdb {

std::vector<IssueRecord> recentIssues() {
    std::lock_guard lock(ledger::publicMutex);
    return {ledger::recent().begin(), ledger::recent().end()};
}

void clearRecentIssues() {
    std::lock_guard lock(ledger::publicMutex);
    ledger::recent().clear();
}

void setIssueHandler(std::function<void(const IssueRecord&)> handler) {
    std::lock_guard lock(ledger::publicMutex);
    ledger::handler() = std::move(handler);
}

void setIssueLedgerPath(const std::string& path) {
    std::lock_guard lock(ledger::publicMutex);
    ledger::pathOverride() = path;
}

std::string getIssueLedgerPath() {
    return ledger::ledgerPath();
}

} // namespace creekdb
