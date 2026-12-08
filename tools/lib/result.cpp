#include "result.h"

#include <algorithm>
#include <cctype>
#include <numeric>

namespace creekdb::check {

std::string renderRow(const Row& row) {
    std::string s;
    for (size_t i = 0; i < row.size(); i++) {
        s += (i ? "|" : "") + render(row[i]);
    }
    return s;
}

std::string normalizeErrorKind(const std::string& kind) {
    std::string r;
    for (char c : kind) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            r += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    return r;
}

std::vector<std::string> splitRow(const std::string& line, size_t numColumns) {
    if (numColumns == 1) {
        return {line};
    }
    std::vector<std::string> cells;
    std::string cur;
    int depth = 0;
    for (char c : line) {
        if (c == '[' || c == '{' || c == '(') {
            depth++;
        } else if ((c == ']' || c == '}' || c == ')') && depth > 0) {
            depth--;
        }
        if (c == '|' && depth == 0) {
            cells.push_back(std::move(cur));
            cur.clear();
        } else {
            cur += c;
        }
    }
    cells.push_back(std::move(cur));
    return cells;
}

static bool rowsEqual(const Row& a, const Row& b, const Tolerance& tol) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (!cellsEqual(a[i], b[i], tol)) {
            return false;
        }
    }
    return true;
}

static std::string rowKey(const Row& row) {
    std::string k;
    for (const auto& c : row) {
        k += sortKey(c);
        k += '\x03';
    }
    return k;
}

static void listRows(std::string& out, const std::string& title, const std::vector<Row>& rows,
    const std::vector<size_t>& indices, size_t max) {
    out += title + " (" + std::to_string(indices.size()) + "):\n";
    for (size_t i = 0; i < indices.size() && i < max; i++) {
        out += "  " + renderRow(rows[indices[i]]) + "\n";
    }
    if (indices.size() > max) {
        out += "  ...\n";
    }
}

CompareOutcome compareRows(const std::vector<Row>& expected, const std::vector<Row>& actual,
    const CompareOptions& options, const std::string& expectedName,
    const std::string& actualName) {
    CompareOutcome outcome;
    const auto& tol = options.tolerance;
    if (options.ordered) {
        size_t n = std::min(expected.size(), actual.size());
        for (size_t i = 0; i < n; i++) {
            if (!rowsEqual(expected[i], actual[i], tol)) {
                outcome.equal = false;
                outcome.diff = "first difference at row " + std::to_string(i) + " (ordered):\n  " +
                               expectedName + ": " + renderRow(expected[i]) + "\n  " + actualName +
                               ": " + renderRow(actual[i]) + "\n";
                break;
            }
        }
        if (expected.size() != actual.size()) {
            outcome.equal = false;
            outcome.diff += "row count: " + expectedName + " " + std::to_string(expected.size()) +
                            ", " + actualName + " " + std::to_string(actual.size()) + "\n";
        }
        return outcome;
    }
    // Multiset: sort both sides by key and compare pairwise.
    std::vector<size_t> ei(expected.size()), ai(actual.size());
    std::iota(ei.begin(), ei.end(), 0);
    std::iota(ai.begin(), ai.end(), 0);
    std::vector<std::string> ek(expected.size()), ak(actual.size());
    for (size_t i = 0; i < expected.size(); i++) {
        ek[i] = rowKey(expected[i]);
    }
    for (size_t i = 0; i < actual.size(); i++) {
        ak[i] = rowKey(actual[i]);
    }
    std::stable_sort(ei.begin(), ei.end(), [&](size_t a, size_t b) { return ek[a] < ek[b]; });
    std::stable_sort(ai.begin(), ai.end(), [&](size_t a, size_t b) { return ak[a] < ak[b]; });
    if (expected.size() == actual.size()) {
        bool all = true;
        for (size_t i = 0; i < ei.size() && all; i++) {
            all = rowsEqual(expected[ei[i]], actual[ai[i]], tol);
        }
        if (all) {
            return outcome;
        }
    }
    // Match row by row: exact key matches first, then any equal row (quadratic, bounded).
    std::vector<bool> usedActual(actual.size(), false);
    std::vector<size_t> unmatchedExpected;
    {
        std::vector<size_t> pending;
        size_t j = 0;
        for (size_t idx : ei) {
            while (j < ai.size() && ak[ai[j]] < ek[idx]) {
                j++;
            }
            size_t k = j;
            bool found = false;
            while (k < ai.size() && ak[ai[k]] == ek[idx]) {
                if (!usedActual[ai[k]] && rowsEqual(expected[idx], actual[ai[k]], tol)) {
                    usedActual[ai[k]] = true;
                    found = true;
                    break;
                }
                k++;
            }
            if (!found) {
                pending.push_back(idx);
            }
        }
        const size_t budget = 50'000'000;
        size_t work = 0;
        for (size_t idx : pending) {
            bool found = false;
            for (size_t a = 0; a < actual.size() && work < budget; a++, work++) {
                if (!usedActual[a] && rowsEqual(expected[idx], actual[a], tol)) {
                    usedActual[a] = true;
                    found = true;
                    break;
                }
            }
            if (!found) {
                unmatchedExpected.push_back(idx);
            }
        }
    }
    std::vector<size_t> unmatchedActual;
    for (size_t a : ai) {
        if (!usedActual[a]) {
            unmatchedActual.push_back(a);
        }
    }
    if (unmatchedExpected.empty() && unmatchedActual.empty()) {
        return outcome;
    }
    outcome.equal = false;
    if (expected.size() != actual.size()) {
        outcome.diff += "row count: " + expectedName + " " + std::to_string(expected.size()) +
                        ", " + actualName + " " + std::to_string(actual.size()) + "\n";
    }
    listRows(outcome.diff, "only in " + expectedName, expected, unmatchedExpected,
        options.maxDiffRows);
    listRows(outcome.diff, "only in " + actualName, actual, unmatchedActual, options.maxDiffRows);
    return outcome;
}

} // namespace creekdb::check
