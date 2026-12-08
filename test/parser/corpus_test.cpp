// Parses every statement of the reference implementation's end-to-end test files
// (ladybug/test/test_files/**/*.test, used only as a query corpus) and reports the success rate.
//
// A statement counts as "valid" unless its expected result is a parser error of the reference
// ("---- error" followed by "Parser exception: ..."); valid statements must parse, the others must
// be rejected. The corpus directory is $CREEKDB_QUERY_CORPUS, <reference corpus>/ladybug/test/test_files
// (test/support/ref_corpus.h) or ../ladybug/test/test_files next to
// the checkout (or next to the worktree directory).
//
// Environment: CREEKDB_CORPUS_VERBOSE=1 prints every failure.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "creekdb/exception.h"
#include "parser/parser.h"
#include "ref_corpus.h"

namespace creekdb::parser::test {
namespace {

namespace fs = std::filesystem;

struct CorpusStatement {
    std::string file;
    int line = 0;
    std::string text;
    bool expectError = false;      // any error
    bool expectParseError = false; // a parser error of the reference
    bool skipped = false;          // in a -SKIP case: the reference does not run it
    bool malformed = false;        // the expected result is not "---- <result>": unknown
};

std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r");
    if (b == std::string::npos) {
        return "";
    }
    const auto e = s.find_last_not_of(" \t\r");
    return s.substr(b, e - b + 1);
}

bool startsWithNoCase(const std::string& s, const std::string& prefix) {
    if (s.size() < prefix.size()) {
        return false;
    }
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::toupper(static_cast<unsigned char>(s[i])) != std::toupper(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

fs::path findCorpus() {
    if (const char* env = std::getenv("CREEKDB_QUERY_CORPUS")) {
        return env;
    }
    const fs::path source = CREEKDB_SOURCE_DIR;
    for (const fs::path& candidate : {fs::path(creekdb::refcorpus::ladybugRoot()) / "test" / "test_files",
                                      source / ".." / "ladybug" / "test" / "test_files",
                                      source / ".." / ".." / "ladybug" / "test" / "test_files"}) {
        if (fs::is_directory(candidate)) {
            return candidate;
        }
    }
    return {};
}

// -DEFINE NAME ARANGE a b      -> "[a,a+1,...,b]"
// -DEFINE NAME REPEAT n "text" -> text repeated n times, ${count} replaced by the repetition index
std::string expandDefine(const std::string& spec) {
    std::istringstream in(spec);
    std::string kind;
    in >> kind;
    if (kind == "ARANGE") {
        long a = 0, b = 0;
        in >> a >> b;
        std::string out = "[";
        for (long i = a; i <= b; ++i) {
            out += std::to_string(i);
            if (i != b) {
                out += ",";
            }
        }
        return out + "]";
    }
    if (kind == "REPEAT") {
        long n = 0;
        in >> n;
        std::string rest;
        std::getline(in, rest);
        rest = trim(rest);
        if (rest.size() >= 2 && rest.front() == '"' && rest.back() == '"') {
            rest = rest.substr(1, rest.size() - 2);
        }
        std::string out;
        for (long i = 0; i < n; ++i) {
            std::string piece = rest;
            for (size_t p; (p = piece.find("${count}")) != std::string::npos;) {
                piece.replace(p, 8, std::to_string(i));
            }
            out += piece;
        }
        return out;
    }
    return spec;
}

std::string substitute(std::string text, const std::map<std::string, std::string>& defines) {
    for (const auto& [name, value] : defines) {
        const std::string key = "${" + name + "}";
        for (size_t p = 0; (p = text.find(key, p)) != std::string::npos; p += value.size()) {
            text.replace(p, key.size(), value);
        }
    }
    return text;
}

bool isDirective(const std::string& trimmed) {
    static const std::regex directive("^-[A-Z_]+( |$)");
    return std::regex_search(trimmed, directive);
}

std::vector<CorpusStatement> readFile(const fs::path& path, const std::string& relative) {
    std::ifstream in(path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    std::vector<CorpusStatement> out;
    std::map<std::string, std::string> defines;
    bool inCase = false, caseSkipped = false, fileSkipped = false;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string t = trim(lines[i]);
        if (t.rfind("-CASE", 0) == 0) {
            inCase = true;
            caseSkipped = false;
            continue;
        }
        if (t == "-SKIP") {
            (inCase ? caseSkipped : fileSkipped) = true;
            continue;
        }
        if (t.rfind("-DEFINE ", 0) == 0) {
            std::istringstream d(t.substr(8));
            std::string name;
            d >> name;
            std::string spec;
            std::getline(d, spec);
            defines[name] = expandDefine(trim(spec));
            continue;
        }
        if (t.rfind("-STATEMENT", 0) != 0) {
            continue;
        }
        CorpusStatement s;
        s.skipped = caseSkipped || fileSkipped;
        s.file = relative;
        s.line = static_cast<int>(i + 1);
        std::string text = t.substr(10);
        size_t j = i + 1;
        for (; j < lines.size(); ++j) {
            const std::string u = trim(lines[j]);
            if (u.rfind("----", 0) == 0 || isDirective(u)) {
                break;
            }
            if (u.rfind("#", 0) == 0) {
                continue;
            }
            text += "\n" + lines[j];
        }
        text = trim(text);
        // [conn2] MATCH ...: the connection the test runner should use.
        static const std::regex connection(R"(^\[conn\w*\]\s*)");
        text = std::regex_replace(text, connection, "");
        s.text = substitute(text, defines);
        // The expected result may come after directives such as -CHECK_ORDER or -PARALLELISM.
        size_t r = j;
        while (r < lines.size() && trim(lines[r]).rfind("----", 0) != 0 &&
               trim(lines[r]).rfind("-STATEMENT", 0) != 0 && trim(lines[r]).rfind("-CASE", 0) != 0) {
            ++r;
        }
        s.malformed = r >= lines.size() || trim(lines[r]).rfind("---- ", 0) != 0;
        if (r < lines.size() && trim(lines[r]).rfind("---- error", 0) == 0 && r + 1 < lines.size()) {
            const std::string message = trim(lines[r + 1]);
            s.expectError = true;
            // Parser exceptions raised while reading data files are not syntax errors.
            s.expectParseError = message.rfind("Parser exception", 0) == 0 &&
                                 !startsWithNoCase(s.text, "LOAD") && !startsWithNoCase(s.text, "COPY");
        }
        out.push_back(std::move(s));
        i = j - 1;
    }
    return out;
}

// Groups messages: "Parser error: line 3:14: expected X but found 'y'\n..." -> "expected X but found".
std::string category(const std::string& message) {
    std::string first = message.substr(0, message.find('\n'));
    static const std::regex position(R"(^Parser error: line \d+:\d+: )");
    first = std::regex_replace(first, position, "");
    const auto found = first.find(" but found");
    if (found != std::string::npos) {
        first = first.substr(0, found + 10);
    }
    static const std::regex quoted(R"('[^']*')");
    return std::regex_replace(first, quoted, "'…'");
}

TEST(CorpusTest, ReferenceTestFiles) {
    const fs::path root = findCorpus();
    if (root.empty()) {
        GTEST_SKIP() << "query corpus not found; set CREEKDB_QUERY_CORPUS";
    }
    std::vector<fs::path> files;
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (entry.is_regular_file() && entry.path().extension() == ".test") {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    const bool verbose = std::getenv("CREEKDB_CORPUS_VERBOSE") != nullptr;

    size_t valid = 0, validParsed = 0, invalid = 0, invalidRejected = 0;
    size_t errorValid = 0, errorValidParsed = 0, skipped = 0, skippedParsed = 0;
    std::map<std::string, std::vector<std::string>> failures; // category -> examples
    std::vector<std::string> wronglyAccepted;
    std::vector<std::string> skippedFailures;
    std::vector<std::string> malformed;
    for (const fs::path& file : files) {
        const std::string relative = fs::relative(file, root).string();
        for (const CorpusStatement& s : readFile(file, relative)) {
            std::string error;
            try {
                parse(s.text);
            } catch (const ParserException& e) {
                error = e.what();
            }
            const std::string where = s.file + ":" + std::to_string(s.line);
            if (s.malformed) {
                malformed.push_back(where + (error.empty() ? "  (parsed)  " : "  (rejected)  ") + s.text);
                continue;
            }
            if (s.skipped) {
                ++skipped;
                if (error.empty()) {
                    ++skippedParsed;
                } else {
                    skippedFailures.push_back(where + "  " + error.substr(0, error.find('\n')));
                }
                continue;
            }
            if (s.expectParseError) {
                ++invalid;
                if (!error.empty()) {
                    ++invalidRejected;
                } else {
                    wronglyAccepted.push_back(where + "  " + s.text);
                }
                continue;
            }
            ++valid;
            if (s.expectError) {
                ++errorValid;
            }
            if (error.empty()) {
                ++validParsed;
                errorValidParsed += s.expectError;
                continue;
            }
            failures[category(error)].push_back(where + "  " + s.text.substr(0, 300) + "\n      " +
                                                error.substr(0, error.find('\n')));
            if (verbose) {
                std::cout << "FAIL " << where << "\n" << s.text << "\n" << error << "\n\n";
            }
        }
    }

    std::vector<std::pair<std::string, std::vector<std::string>>> sorted(failures.begin(), failures.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.second.size() > b.second.size(); });
    std::cout << "Corpus: " << files.size() << " files, " << valid + invalid << " statements\n";
    std::cout << "  valid statements parsed: " << validParsed << " / " << valid << " ("
              << (valid ? 100.0 * validParsed / valid : 0.0) << "%)\n";
    std::cout << "    of which expected to fail later (binder/runtime error): " << errorValidParsed
              << " / " << errorValid << "\n";
    std::cout << "  expected parser errors rejected: " << invalidRejected << " / " << invalid << "\n";
    std::cout << "  statements in -SKIP cases (not run by the reference) parsed: " << skippedParsed
              << " / " << skipped << "\n";
    for (const auto& [cat, examples] : sorted) {
        std::cout << "  [" << examples.size() << "] " << cat << "\n";
        for (size_t i = 0; i < std::min<size_t>(examples.size(), 3); ++i) {
            std::cout << "      " << examples[i] << "\n";
        }
    }
    for (const std::string& m : malformed) {
        std::cout << "  malformed expected result, not counted: " << m << "\n";
    }
    if (verbose) {
        for (const std::string& f : skippedFailures) {
            std::cout << "  skipped case, not parsed: " << f << "\n";
        }
    }
    for (const std::string& w : wronglyAccepted) {
        std::cout << "  accepted but the reference rejects: " << w << "\n";
    }
    EXPECT_EQ(validParsed, valid);
    EXPECT_EQ(invalidRejected, invalid);
}

} // namespace
} // namespace creekdb::parser::test
