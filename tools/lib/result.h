#pragma once

#include <string>
#include <vector>

#include "cell.h"

namespace creekdb::check {

using Row = std::vector<Cell>;

// The outcome of one statement, from either system.
struct ResultTable {
    bool ok = true;
    // Error class when !ok: ours is an ErrorKind name ("BINDER"), Kuzu's the word before
    // " exception:" in its message ("Binder").
    std::string errorKind;
    std::string errorMessage;
    std::vector<std::string> columns;
    std::vector<Row> rows;
    double compileMs = -1;
    double executeMs = -1;

    static ResultTable error(std::string kind, std::string message) {
        ResultTable t;
        t.ok = false;
        t.errorKind = std::move(kind);
        t.errorMessage = std::move(message);
        return t;
    }
};

struct CompareOptions {
    bool ordered = false;
    Tolerance tolerance;
    // At most this many unmatched rows of each side are listed in the diff.
    size_t maxDiffRows = 10;
};

struct CompareOutcome {
    bool equal = true;
    std::string diff; // empty when equal
};

// Compares row sets: in order when options.ordered, otherwise as multisets (sorted by sortKey and
// compared pairwise; if that fails because of rounding at key boundaries, rows are matched one by
// one). `expectedName` / `actualName` label the two sides in the diff.
CompareOutcome compareRows(const std::vector<Row>& expected, const std::vector<Row>& actual,
    const CompareOptions& options, const std::string& expectedName = "expected",
    const std::string& actualName = "actual");

// Normalizes an error class name for comparison: "Binder", "BINDER", "binder" -> "binder".
std::string normalizeErrorKind(const std::string& kind);

std::string renderRow(const Row& row);

// Splits one expected row "a|b|[1, 2]" into cells. '|' inside brackets or braces does not split;
// a row of a single-column result is never split.
std::vector<std::string> splitRow(const std::string& line, size_t numColumns);

} // namespace creekdb::check
