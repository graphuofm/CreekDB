#include "kuzu_test_file.h"

#include <cctype>
#include <map>
#include <regex>
#include <sstream>

#include "process.h"

namespace creekdb::check {

std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) {
        return s;
    }
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

static std::string trimmed(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) {
        return "";
    }
    size_t b = s.find_last_not_of(" \t\r");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> readStatementLines(const std::string& path) {
    std::vector<std::string> statements;
    std::istringstream in(readFile(path));
    std::string line;
    while (std::getline(in, line)) {
        line = trimmed(line);
        if (line.empty() || line.rfind("//", 0) == 0 || line[0] == '#') {
            continue;
        }
        while (!line.empty() && (line.back() == ';' || line.back() == ' ')) {
            line.pop_back();
        }
        if (!line.empty()) {
            statements.push_back(line);
        }
    }
    return statements;
}

namespace {

struct Line {
    int number;
    std::string text;
};

// A directive line: '-' followed by an upper-case word.
bool isDirective(const std::string& s) {
    return s.size() >= 2 && s[0] == '-' && (std::isupper(static_cast<unsigned char>(s[1])));
}

std::string directiveName(const std::string& s) {
    size_t end = s.find_first_of(" \t");
    return s.substr(1, end == std::string::npos ? std::string::npos : end - 1);
}

std::string directiveArg(const std::string& s) {
    size_t sp = s.find_first_of(" \t");
    return sp == std::string::npos ? "" : trimmed(s.substr(sp + 1));
}

// Expands -DEFINE_STATEMENT_BLOCK / -INSERT_STATEMENT_BLOCK.
std::vector<Line> expandBlocks(const std::vector<Line>& lines) {
    std::map<std::string, std::vector<Line>> blocks;
    std::vector<Line> rest;
    for (size_t i = 0; i < lines.size(); i++) {
        const auto& t = lines[i].text;
        if (isDirective(t) && directiveName(t) == "DEFINE_STATEMENT_BLOCK") {
            std::string name = directiveArg(t);
            if (!name.empty() && name.back() == '[') {
                name.pop_back();
            }
            name = trimmed(name);
            std::vector<Line> body;
            for (i++; i < lines.size() && trimmed(lines[i].text) != "]"; i++) {
                body.push_back(lines[i]);
            }
            blocks[name] = std::move(body);
            continue;
        }
        rest.push_back(lines[i]);
    }
    std::vector<Line> out;
    for (const auto& l : rest) {
        if (isDirective(l.text) && directiveName(l.text) == "INSERT_STATEMENT_BLOCK") {
            auto it = blocks.find(directiveArg(l.text));
            if (it != blocks.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
                continue;
            }
        }
        out.push_back(l);
    }
    return out;
}

} // namespace

KuzuTestFile parseKuzuTestFile(const std::string& path) {
    KuzuTestFile file;
    file.path = path;
    std::vector<Line> raw;
    {
        std::istringstream in(readFile(path));
        std::string text;
        int n = 0;
        while (std::getline(in, text)) {
            if (!text.empty() && text.back() == '\r') {
                text.pop_back();
            }
            raw.push_back({++n, text});
        }
    }
    std::vector<Line> lines = expandBlocks(raw);

    size_t i = 0;
    // Header: up to the line "--" (or the first -CASE).
    for (; i < lines.size(); i++) {
        std::string t = trimmed(lines[i].text);
        if (t == "--") {
            i++;
            break;
        }
        if (isDirective(t) && directiveName(t) == "CASE") {
            break;
        }
        if (!isDirective(t)) {
            continue;
        }
        std::string name = directiveName(t), arg = directiveArg(t);
        if (name == "DATASET") {
            std::istringstream ss(arg);
            std::string format, dir, extra;
            ss >> format >> dir >> extra;
            file.datasetFormat = format;
            static const std::regex toParquet(R"(CSV_TO_PARQUET\((.*)\))");
            std::smatch m;
            if (std::regex_match(dir, m, toParquet)) {
                // The same data converted to Parquet by Kuzu's runner: load the CSV instead.
                dir = m[1];
                file.datasetFormat = "CSV";
            }
            if (format == "KUZU") {
                file.skip = "dataset is a Kuzu database file";
            }
            // A second path after the dataset (ddl.test) does not change what is loaded.
            file.dataset = (dir == "empty" || dir == "EMPTY") ? "" : dir;
        } else if (name == "SKIP" || name == "WASM_ONLY") {
            file.skip = "-" + name + " in file header";
        } else if (name == "BUFFER_POOL_SIZE") {
            file.bufferPoolBytes = std::atol(arg.c_str());
        }
    }

    KuzuCase* current = nullptr;
    KuzuStep* step = nullptr;
    bool pendingReload = false;
    std::string pendingName;
    bool caseCheckOrder = false, caseCheckColumnNames = false;
    bool nextCheckOrder = false, nextCheckColumnNames = false;
    auto skipCase = [&](const std::string& why) {
        if (current && current->skip.empty()) {
            current->skip = why;
        }
    };
    for (; i < lines.size(); i++) {
        const std::string& t = lines[i].text;
        std::string tt = trimmed(t);
        if (tt.rfind("----", 0) == 0) {
            if (!step) {
                continue;
            }
            std::string spec = trimmed(tt.substr(4));
            if (spec == "ok") {
                step->expect = KuzuStep::Expect::OK;
            } else if (spec == "error" || spec == "error(regex)") {
                step->expect = spec == "error" ? KuzuStep::Expect::ERROR : KuzuStep::Expect::ERROR_REGEX;
                for (i++; i < lines.size(); i++) {
                    std::string e = trimmed(lines[i].text);
                    if (e.empty() || isDirective(e)) {
                        i--;
                        break;
                    }
                    step->expected.push_back(lines[i].text);
                }
            } else if (spec == "hash") {
                step->expect = KuzuStep::Expect::HASH;
                if (i + 1 < lines.size()) {
                    step->expected.push_back(lines[++i].text);
                }
            } else {
                step->expect = KuzuStep::Expect::ROWS;
                step->expectedCount = std::atol(spec.c_str());
                // With -CHECK_COLUMN_NAMES the count includes the header line.
                long want = step->expectedCount;
                if (i + 1 < lines.size() && lines[i + 1].text.rfind("<FILE>:", 0) == 0) {
                    step->expect = KuzuStep::Expect::FILE;
                    i++;
                } else {
                    for (long r = 0; r < want && i + 1 < lines.size(); r++) {
                        step->expected.push_back(lines[++i].text);
                    }
                }
            }
            step = nullptr;
            continue;
        }
        if (!isDirective(tt)) {
            // Continuation of a statement's text.
            if (step && !tt.empty() && tt[0] != '#') {
                step->text += "\n" + t;
            }
            continue;
        }
        std::string name = directiveName(tt), arg = directiveArg(tt);
        if (name == "CASE") {
            file.cases.push_back(KuzuCase{arg, lines[i].number, {}, ""});
            current = &file.cases.back();
            step = nullptr;
            pendingReload = false;
            caseCheckOrder = caseCheckColumnNames = nextCheckOrder = nextCheckColumnNames = false;
            continue;
        }
        if (!current) {
            continue;
        }
        if (name == "STATEMENT") {
            KuzuStep s;
            s.line = lines[i].number;
            s.name = pendingName;
            pendingName.clear();
            s.text = arg;
            s.checkOrder = caseCheckOrder || nextCheckOrder;
            s.checkColumnNames = caseCheckColumnNames || nextCheckColumnNames;
            nextCheckOrder = nextCheckColumnNames = false;
            if (!arg.empty() && arg[0] == '[') {
                skipCase("multiple connections");
            }
            if (pendingReload) {
                KuzuStep r;
                r.kind = KuzuStep::Kind::RELOAD;
                r.line = s.line;
                current->steps.push_back(r);
                pendingReload = false;
            }
            current->steps.push_back(std::move(s));
            step = &current->steps.back();
        } else if (name == "LOG") {
            pendingName = arg;
        } else if (name == "CHECK_ORDER") {
            if (step) {
                step->checkOrder = true;
            } else {
                // Before the first statement it applies to the whole case, later to the next one.
                (current->steps.empty() ? caseCheckOrder : nextCheckOrder) = true;
            }
        } else if (name == "CHECK_COLUMN_NAMES") {
            if (step) {
                step->checkColumnNames = true;
            } else {
                (current->steps.empty() ? caseCheckColumnNames : nextCheckColumnNames) = true;
            }
        } else if (name == "RELOADDB") {
            pendingReload = true;
            step = nullptr;
        } else if (name == "SKIP" || name == "WASM_ONLY") {
            skipCase("-" + name);
        } else if (name == "CREATE_CONNECTION" || name == "BEGIN_CONCURRENT_EXECUTION") {
            skipCase("multiple connections");
        } else if (name == "BATCH_STATEMENTS") {
            skipCase("statements read from a file");
        } else if (name == "IMPORT_DATABASE") {
            skipCase("imports a database");
        } else if (name == "DEFINE") {
            skipCase("-DEFINE generated statements");
        } else if (name == "REMOVE_FILE" || name == "INSERT_DATASET_BY_ROW" ||
                   name == "CREATE_DATASET_SCHEMA" || name == "MULTI_COPY_RANDOM" ||
                   name == "CHECKPOINT_WAIT_TIMEOUT") {
            skipCase("-" + name);
        }
        // Everything else (PARALLELISM, BUFFER_POOL_SIZE, SKIP_IN_MEM, ...) does not change
        // the answer.
    }
    for (auto& c : file.cases) {
        for (const auto& s : c.steps) {
            if (s.text.find("${") != std::string::npos &&
                (s.text.find("${") != s.text.find("${KUZU_ROOT_DIRECTORY}") ||
                    s.text.find("${DATABASE_PATH}") != std::string::npos)) {
                bool onlyKnown = true;
                static const std::regex var(R"(\$\{([A-Za-z_0-9]+)\})");
                for (std::sregex_iterator it(s.text.begin(), s.text.end(), var), end; it != end; ++it) {
                    std::string v = (*it)[1];
                    onlyKnown &= v == "KUZU_ROOT_DIRECTORY" || v == "KUZU_EXPORT_DB_DIRECTORY";
                }
                if (!onlyKnown && c.skip.empty()) {
                    c.skip = "uses test-runner variables";
                }
            }
        }
    }
    return file;
}

} // namespace creekdb::check
