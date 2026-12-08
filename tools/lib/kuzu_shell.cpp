#include "kuzu_shell.h"

#include <cstdlib>
#include <filesystem>
#include <regex>

namespace creekdb::check {

std::vector<std::vector<std::string>> parseCsv(std::string_view text) {
    std::vector<std::vector<std::string>> records;
    std::vector<std::string> record;
    std::string field;
    bool inQuotes = false, any = false;
    for (size_t i = 0; i < text.size(); i++) {
        char c = text[i];
        if (inQuotes) {
            if (c == '"') {
                if (i + 1 < text.size() && text[i + 1] == '"') {
                    field += '"';
                    i++;
                } else {
                    inQuotes = false;
                }
            } else {
                field += c;
            }
            continue;
        }
        if (c == '"') {
            inQuotes = true;
            any = true;
        } else if (c == ',') {
            record.push_back(std::move(field));
            field.clear();
            any = true;
        } else if (c == '\n') {
            record.push_back(std::move(field));
            field.clear();
            records.push_back(std::move(record));
            record.clear();
            any = false;
        } else if (c != '\r') {
            field += c;
            any = true;
        }
    }
    if (any || !field.empty() || !record.empty()) {
        record.push_back(std::move(field));
        records.push_back(std::move(record));
    }
    return records;
}

KuzuShell::KuzuShell(std::string binary, std::string scratchDir)
    : binary_(std::move(binary)), scratch_(std::move(scratchDir)) {
    makeDirectories(scratch_);
}

std::string KuzuShell::toShellLine(std::string_view statement) {
    std::string s;
    char quote = 0;
    for (size_t i = 0; i < statement.size(); i++) {
        char c = statement[i];
        if (quote) {
            s += c;
            if (c == '\\' && i + 1 < statement.size()) {
                s += statement[++i];
            } else if (c == quote) {
                quote = 0;
            }
            continue;
        }
        // Comments would swallow the rest of the joined line; the shell does not need them.
        if (c == '/' && i + 1 < statement.size() && statement[i + 1] == '/') {
            while (i + 1 < statement.size() && statement[i + 1] != '\n') {
                i++;
            }
            continue;
        }
        if (c == '/' && i + 1 < statement.size() && statement[i + 1] == '*') {
            size_t end = statement.find("*/", i + 2);
            i = end == std::string_view::npos ? statement.size() : end + 1;
            s += ' ';
            continue;
        }
        if (c == '\'' || c == '"' || c == '`') {
            quote = c;
        }
        s += (c == '\n' || c == '\r' || c == '\t') ? ' ' : c;
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == ';')) {
        s.pop_back();
    }
    size_t first = s.find_first_not_of(' ');
    return (first == std::string::npos ? std::string() : s.substr(first)) + ";";
}

static constexpr uintmax_t MAX_OUTPUT_BYTES = uintmax_t{256} << 20;

static std::string marker(size_t i) {
    return "__creekdbmark" + std::to_string(i);
}

ShellRun KuzuShell::run(const std::string& databasePath, const std::vector<std::string>& statements,
    double timeoutSeconds, bool readOnly, const std::vector<std::string>& extraArgs) const {
    std::string script;
    script += "RETURN 0 AS " + marker(0) + ";\n";
    for (size_t i = 0; i < statements.size(); i++) {
        script += toShellLine(statements[i]) + "\n";
        script += "RETURN 0 AS " + marker(i + 1) + ";\n";
    }
    std::string in = uniquePath(scratch_, "kz_in_", ".cypher");
    std::string out = uniquePath(scratch_, "kz_out_", ".txt");
    std::string history = uniquePath(scratch_, "kz_hist_", "");
    makeDirectories(history);
    writeFile(in, script);
    std::vector<std::string> argv{binary_, "-m", "csv", "-b", "-p", history};
    if (readOnly) {
        argv.push_back("-r");
    }
    argv.insert(argv.end(), extraArgs.begin(), extraArgs.end());
    if (!databasePath.empty()) {
        argv.push_back(databasePath);
    }
    ProcessResult proc = runProcess(argv, in, out, out, timeoutSeconds);
    std::string output;
    try {
        // A runaway result must not take the host down: the statements in it count as lost.
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(out, ec);
        if (!ec && bytes <= MAX_OUTPUT_BYTES) {
            output = readFile(out);
        }
    } catch (...) {
    }
    removeAll(in);
    removeAll(out);
    removeAll(history);
    ShellRun run = parseOutput(output, statements.size());
    run.process = proc;
    run.rawOutput = std::move(output);
    if (!proc.succeeded() && run.results.size() < statements.size()) {
        run.problem = "reference shell " + proc.describe() +
                      (run.problem.empty() ? "" : "; " + run.problem);
    }
    return run;
}

static bool startsWith(std::string_view s, std::string_view p) {
    return s.substr(0, p.size()) == p;
}

// Output of one statement: an error, or CSV with a header line followed by "(N tuples)",
// "(M columns)" and "Time: Xms (compiling), Yms (executing)".
static ResultTable parseSegment(const std::vector<std::string_view>& allLines, std::string& problem) {
    // Several statements in one (e.g. "RETURN 1; RETURN 2"): keep the output of the last.
    size_t total = allLines.size();
    while (total > 0 && allLines[total - 1].empty()) {
        total--;
    }
    size_t begin = 0;
    for (size_t k = 0; k + 1 < total; k++) {
        if (startsWith(allLines[k], "Time: ")) {
            begin = k + 1;
        }
    }
    std::vector<std::string_view> lines(allLines.begin() + static_cast<long>(begin),
        allLines.begin() + static_cast<long>(total));
    size_t end = lines.size();
    if (end == 0) {
        return ResultTable{};
    }
    if (startsWith(lines[0], "Error: ")) {
        std::string message;
        for (size_t i = 0; i < end; i++) {
            message += std::string(i == 0 ? lines[i].substr(7) : lines[i]) + (i + 1 < end ? "\n" : "");
        }
        std::string kind;
        auto pos = message.find(" exception:");
        if (pos != std::string::npos && pos < 40) {
            kind = message.substr(0, pos);
        }
        return ResultTable::error(kind, message);
    }
    ResultTable table;
    static const std::regex timeRe(R"(Time: ([0-9.]+)ms \(compiling\), ([0-9.]+)ms \(executing\))");
    static const std::regex tuplesRe(R"(\((\d+) tuples?\))");
    static const std::regex columnsRe(R"(\((\d+) columns?\))");
    std::cmatch m;
    long expectedRows = -1;
    if (end >= 3 && std::regex_match(lines[end - 1].begin(), lines[end - 1].end(), m, timeRe)) {
        table.compileMs = std::atof(m[1].str().c_str());
        table.executeMs = std::atof(m[2].str().c_str());
        if (std::regex_match(lines[end - 3].begin(), lines[end - 3].end(), m, tuplesRe) &&
            std::regex_match(lines[end - 2].begin(), lines[end - 2].end(), m, columnsRe)) {
            std::regex_match(lines[end - 3].begin(), lines[end - 3].end(), m, tuplesRe);
            expectedRows = std::atol(m[1].str().c_str());
            end -= 3;
        }
    }
    std::string csv;
    for (size_t i = 0; i < end; i++) {
        csv += std::string(lines[i]) + "\n";
    }
    auto records = parseCsv(csv);
    if (records.empty()) {
        return table;
    }
    table.columns = records[0];
    for (size_t r = 1; r < records.size(); r++) {
        Row row;
        for (const auto& field : records[r]) {
            row.push_back(parseCell(field));
        }
        table.rows.push_back(std::move(row));
    }
    if (expectedRows >= 0 && static_cast<long>(table.rows.size()) != expectedRows) {
        problem = "reference output has " + std::to_string(table.rows.size()) +
                  " rows but reports " + std::to_string(expectedRows);
    }
    return table;
}

ShellRun KuzuShell::parseOutput(const std::string& output, size_t count) {
    ShellRun run;
    std::vector<std::string_view> lines;
    std::string_view all(output);
    size_t pos = 0;
    while (pos <= all.size()) {
        size_t nl = all.find('\n', pos);
        if (nl == std::string_view::npos) {
            if (pos < all.size()) {
                lines.push_back(all.substr(pos));
            }
            break;
        }
        lines.push_back(all.substr(pos, nl - pos));
        pos = nl + 1;
    }
    // Locate the marker blocks: header line, "0", then the stats lines.
    auto findMarker = [&](size_t i, size_t from) -> size_t {
        std::string m = marker(i);
        for (size_t l = from; l < lines.size(); l++) {
            if (lines[l] == m && l + 1 < lines.size() && lines[l + 1] == "0") {
                return l;
            }
        }
        return lines.size();
    };
    auto skipMarker = [&](size_t l) {
        l += 2;
        for (int k = 0; k < 3 && l < lines.size(); k++) {
            if (startsWith(lines[l], "(1 tuple") || startsWith(lines[l], "(1 column") ||
                startsWith(lines[l], "Time: ")) {
                l++;
            }
        }
        return l;
    };
    size_t at = findMarker(0, 0);
    if (at == lines.size()) {
        run.problem = "reference shell produced no output";
        return run;
    }
    size_t cursor = skipMarker(at);
    for (size_t i = 0; i < count; i++) {
        size_t next = findMarker(i + 1, cursor);
        if (next == lines.size()) {
            run.problem = "reference output ends inside statement " + std::to_string(i);
            break;
        }
        std::vector<std::string_view> segment(lines.begin() + static_cast<long>(cursor),
            lines.begin() + static_cast<long>(next));
        std::string problem;
        run.results.push_back(parseSegment(segment, problem));
        if (!problem.empty() && run.problem.empty()) {
            run.problem = "statement " + std::to_string(i) + ": " + problem;
        }
        cursor = skipMarker(next);
    }
    return run;
}

} // namespace creekdb::check
