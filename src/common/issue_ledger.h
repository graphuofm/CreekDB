#pragma once

#include <string>
#include <utility>
#include <vector>

namespace creekdb::ledger {

// The issue ledger: everything that needs a developer's attention, each entry with the query and
// the data it ran on so it can be reproduced. The latest entries of the process are always kept in
// memory (public interface: creekdb/diagnostics.h, CALL SHOW_ISSUES()). They also go to an append-only
// JSON Lines file when the environment variable CREEKDB_ISSUE_LEDGER names one (ctest and the testing
// tools set it) or setIssueLedgerPath did. scripts/issues.sh summarises the file.
enum class IssueKind {
    CPU_FALLBACK,      // rows of a query were processed on the CPU instead of the GPU
    GPU_SLOWER,        // our GPU execution was slower than the CPU reference (LadybugDB / Kuzu)
    CARDINALITY_ERROR, // planner estimate and actual row count differ by more than 10x
    RESULT_MISMATCH,   // our result differs from the reference's for the same query and data
};

const char* issueKindName(IssueKind kind);

struct Issue {
    IssueKind kind;
    // What to look at: operator or function name plus source location, e.g.
    // "HashJoin#3 (src/processor/hash_join.cpp:120)". Entries with the same kind, where and query
    // are counted as one issue in the summary.
    std::string where;
    // Why, in one line, e.g. "regexp_replace with a backreference has no GPU kernel".
    std::string reason;
    // Filled from the current QueryScope when left empty.
    std::string query;
    std::string parameters;
    std::string data;
    // Measurements, e.g. {"estimated", "12"}, {"actual", "3400"}.
    std::vector<std::pair<std::string, std::string>> detail;
};

// Whether issues are recorded at all: callers can skip building an expensive one otherwise.
bool enabled();
void record(Issue issue);

// Engine-side shorthand: rows were processed on the CPU at `where` because of `reason`.
void cpuFallback(std::string where, std::string reason,
    std::vector<std::pair<std::string, std::string>> detail = {});

// Sets the query and data that issues raised on this thread refer to, for the lifetime of the
// scope. Connection sets it for every statement; data is the database path plus the dataset tag
// from CREEKDB_LEDGER_DATA (set by test runners, e.g. "tinysnb: ladybug/dataset/tinysnb").
// The statement this thread records issues for, as QueryScope set it.
struct QueryContext {
    std::string query, parameters, data;
};
QueryContext currentQueryContext();

class QueryScope {
public:
    QueryScope(std::string query, std::string parameters, std::string databasePath);
    // The same statement on a worker thread (ARCH-H3).
    explicit QueryScope(QueryContext context);
    ~QueryScope();
    QueryScope(const QueryScope&) = delete;
    QueryScope& operator=(const QueryScope&) = delete;

private:
    std::string previousQuery_, previousParameters_, previousData_;
};

} // namespace creekdb::ledger
