#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "process.h"
#include "result.h"

namespace creekdb::check {

// Drives the reference system (Kuzu 0.11.3 shell, called LadybugDB in reports) as a black box:
// statements go to its stdin in CSV output mode, each followed by a marker query
// (RETURN 0 AS __creekdbmark<i>) so that the output of every statement can be cut out reliably.
// Values come back as text (Kuzu's Value::toString) and are parsed into untyped cells.
//
// Limits of what the shell's output can tell: NULL and '' both print as "" (compareRows treats
// them as equal), doubles are printed with 6 decimals, strings inside lists are unquoted.
struct ShellRun {
    // One per statement given; when the shell died early, the remaining statements are missing.
    std::vector<ResultTable> results;
    // Non-empty when the process did not finish normally (timeout, crash) or its output could not
    // be cut into statements.
    std::string problem;
    ProcessResult process;
    std::string rawOutput;
};

class KuzuShell {
public:
    KuzuShell(std::string binary, std::string scratchDir);

    // Runs the statements in one shell process on `databasePath` (empty: in-memory database).
    ShellRun run(const std::string& databasePath, const std::vector<std::string>& statements,
        double timeoutSeconds, bool readOnly = false, const std::vector<std::string>& extraArgs = {}) const;

    // Parses the shell's stdout for `count` statements (exposed for tests and for cached output).
    static ShellRun parseOutput(const std::string& output, size_t count);

    // One statement as a single shell input line ending in ';' (newlines outside string literals
    // become spaces).
    static std::string toShellLine(std::string_view statement);

    const std::string& binary() const { return binary_; }

private:
    std::string binary_;
    std::string scratch_;
};

// RFC 4180 records: ',' separated, '"' quoted with "" as escaped quote, '\n' ends a record.
std::vector<std::vector<std::string>> parseCsv(std::string_view text);

} // namespace creekdb::check
