// AP-21: the examples in the docs run. Reads docs/*.md, runs every example through the engine and
// compares it with the output the document shows, so that the docs cannot quietly go stale.
//
// A fenced code block is an example when its language is one of these:
//   cypher   statements for the `creekdb` shell, run in-process in CSV mode (`creekdb --mode csv`)
//   shell    a bash script; `creekdb` is on the PATH
//   cpp, c   a whole program, compiled against the build tree and run
//   python   a whole program, run with the `creekdb` module on the path
// Any other language (bash, text, cmake, ...) is not run.
//
// The next code block may hold what the example must produce:
//   output   its standard output, exactly
//   error    the example must fail; for cypher the shell's error message, exactly
//   sample   the example must succeed; the text is illustrative and not compared (plans, clocks)
// Without any of these, the example only has to succeed and print nothing but DDL status lines.
//
// Each `## ` heading starts an empty in-memory database and an empty working directory; within a
// section the examples run in document order, as a reader pasting them would.
//
// DocsCoverage.* checks the other way round: every public name of the headers and of the Python
// package appears in docs/api.md. There `prefix_{a,b}` in the document stands for prefix_a, prefix_b.
#include <gtest/gtest.h>

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>

#include "creekdb/creekdb.h"
#include "process.h"
#include "shell.h"

namespace fs = std::filesystem;
using namespace creekdb;

namespace {

constexpr uint64_t GPU_MEMORY = 1ull << 30; // the GPU is shared: tests stay within 1 GiB
constexpr double TIMEOUT_SECONDS = 300;

struct Fence {
    std::string language;
    std::string text;
    int line = 0; // of the opening fence
};

struct Section {
    std::string title;
    std::vector<Fence> fences;
};

std::string readWhole(const fs::path& path) {
    std::ifstream in(path);
    std::stringstream content;
    content << in.rdbuf();
    return content.str();
}

std::vector<Section> parseDocument(const fs::path& path) {
    std::vector<Section> sections{{"(top)", {}}};
    std::ifstream in(path);
    std::string line;
    int number = 0;
    bool inside = false;
    Fence fence;
    while (std::getline(in, line)) {
        number++;
        if (line.rfind("```", 0) == 0) {
            if (inside) {
                sections.back().fences.push_back(fence);
            } else {
                fence = Fence{line.substr(3), "", number};
            }
            inside = !inside;
        } else if (inside) {
            fence.text += line + "\n";
        } else if (line.rfind("## ", 0) == 0) {
            sections.push_back({line.substr(3), {}});
        }
    }
    EXPECT_FALSE(inside) << path << ": the code block opened at line " << fence.line << " is not closed";
    return sections;
}

std::string withoutTrailingNewlines(std::string s) {
    while (!s.empty() && s.back() == '\n') {
        s.pop_back();
    }
    return s;
}

bool isRunnable(const std::string& language) {
    return language == "cypher" || language == "shell" || language == "cpp" || language == "c" ||
           language == "python";
}

bool isExpectation(const std::string& language) {
    return language == "output" || language == "error" || language == "sample";
}

// CSV output made of status tables only ("result" and one line), as DDL statements print.
bool onlyStatusLines(const std::string& output) {
    std::istringstream in(output);
    std::string line;
    bool afterHeader = false; // some statements print a status table with no row
    while (std::getline(in, line)) {
        if (line == "result") {
            afterHeader = true;
        } else if (afterHeader) {
            afterHeader = false;
        } else {
            return false;
        }
    }
    return true;
}

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::string part;
    std::istringstream in(text);
    while (std::getline(in, part, separator)) {
        if (!part.empty()) {
            parts.push_back(part);
        }
    }
    return parts;
}

class DocTest : public ::testing::Test {
public:
    explicit DocTest(fs::path path) : path_(std::move(path)) {}

    void TestBody() override {
        const fs::path work = fs::temp_directory_path() / ("creekdb_docs_" + std::to_string(getpid()));
        const fs::path before = fs::current_path();
        for (const Section& section : parseDocument(path_)) {
            fs::remove_all(work);
            fs::create_directories(work);
            fs::current_path(work);
            runSection(section);
            fs::current_path(before);
        }
        fs::remove_all(work);
        std::printf("%s: %d examples ran, %d skipped\n", path_.filename().c_str(), ran_, skipped_);
    }

private:
    void fail(const Fence& fence, const std::string& message) {
        ADD_FAILURE_AT(path_.c_str(), fence.line) << fence.language << " example:\n" << fence.text << message;
    }

    void runSection(const Section& section) {
        std::unique_ptr<Database> database;
        std::unique_ptr<shell::Shell> shell;
        std::ostringstream out, err;
        for (size_t i = 0; i < section.fences.size(); i++) {
            const Fence& fence = section.fences[i];
            if (isExpectation(fence.language)) {
                const bool attached = i > 0 && isRunnable(section.fences[i - 1].language);
                if (!attached) {
                    fail(fence, "this block follows no example");
                }
                continue;
            }
            if (!isRunnable(fence.language)) {
                continue;
            }
            const Fence* expected = nullptr;
            if (i + 1 < section.fences.size()) {
                const Fence& next = section.fences[i + 1];
                if (isExpectation(next.language)) {
                    expected = &next;
                }
            }
            if (fence.language == "cypher") {
                if (!shell) {
                    SystemConfig config;
                    config.gpuMemoryLimit = GPU_MEMORY;
                    database = std::make_unique<Database>("", config);
                    shell::ShellSettings settings;
                    settings.print.mode = shell::OutputMode::CSV;
                    shell = std::make_unique<shell::Shell>(*database, out, err, settings);
                }
                out.str("");
                err.str("");
                const bool ok = shell->runScript(fence.text);
                ran_++;
                check(fence, expected, ok, out.str(), err.str());
            } else {
                runProgram(fence, expected);
            }
        }
    }

    void check(const Fence& fence, const Fence* expected, bool ok, const std::string& out, const std::string& err) {
        if (expected && expected->language == "error") {
            if (ok) {
                fail(fence, "expected it to fail, but it succeeded; standard output:\n" + out);
            } else if (fence.language == "cypher" &&
                       withoutTrailingNewlines(err) != withoutTrailingNewlines(expected->text)) {
                fail(fence, "--- expected error\n" + expected->text + "--- actual error\n" + err);
            }
            return;
        }
        if (!ok) {
            fail(fence, "it failed:\n" + err + "\nstandard output:\n" + out);
            return;
        }
        if (expected && expected->language == "sample") {
            return;
        }
        if (!expected) {
            if (!onlyStatusLines(out)) {
                fail(fence, "it printed output the document does not show:\n" + out);
            }
        } else if (withoutTrailingNewlines(out) != withoutTrailingNewlines(expected->text)) {
            fail(fence, "--- expected\n" + expected->text + "--- actual\n" + out + "--- stderr\n" + err);
        }
    }

    void runProgram(const Fence& fence, const Fence* expected) {
        const std::string name = "example_" + std::to_string(fence.line);
        const std::string stdoutPath = name + ".stdout", stderrPath = name + ".stderr";
        std::vector<std::string> command;
        if (fence.language == "shell") {
            check::writeFile(name + ".sh", fence.text);
            command = {"/usr/bin/env", "bash", "-e", name + ".sh"};
        } else if (fence.language == "python") {
#ifdef CREEKDB_DOCS_PYTHON
            check::writeFile(name + ".py", fence.text);
            command = {CREEKDB_DOCS_PYTHON, "-B", name + ".py"};
#else
            skipped_++;
            return;
#endif
        } else if (!compile(fence, name)) {
            ran_++;
            return;
        } else {
            command = {"./" + name};
        }
        const auto result = check::runProcess(command, "", stdoutPath, stderrPath, TIMEOUT_SECONDS);
        ran_++;
        const std::string out = check::readFile(stdoutPath), err = check::readFile(stderrPath);
        check(fence, expected, result.succeeded(), out, result.succeeded() ? err : result.describe() + "\n" + err);
    }

    bool compile(const Fence& fence, const std::string& name) {
        const bool isCpp = fence.language == "cpp";
        const std::string source = name + (isCpp ? ".cpp" : ".c"), log = name + ".compile";
        check::writeFile(source, fence.text);
        std::vector<std::string> command{isCpp ? CREEKDB_DOCS_CXX : CREEKDB_DOCS_CC};
        if (isCpp) {
            command.push_back("-std=c++20");
        } else {
            for (const char* flag : {"-std=c99", "-pedantic", "-Wall"}) {
                command.push_back(flag);
            }
        }
        command.push_back("-I" CREEKDB_DOCS_ROOT "/include");
        // Only this header exposes libcudf types.
        if (fence.text.find("temporal_stream.h") != std::string::npos) {
            for (const auto& dir : split(CREEKDB_DOCS_DEP_INCLUDES, ':')) {
                command.push_back("-I" + dir);
            }
        }
        command.push_back(source);
        for (const auto& flag : split(CREEKDB_DOCS_LINK_FLAGS, ' ')) {
            command.push_back(flag);
        }
        for (const char* flag : {"-L" CREEKDB_DOCS_LIB_DIR, "-lcreekdb", "-Wl,-rpath," CREEKDB_DOCS_LIB_DIR,
                 "-Wl,--allow-shlib-undefined"}) {
            command.push_back(flag);
        }
        command.push_back("-o");
        command.push_back(name);
        const auto result = check::runProcess(command, "", log, log, TIMEOUT_SECONDS);
        if (!result.succeeded()) {
            fail(fence, "it does not compile: " + result.describe() + "\n" + check::readFile(log));
        }
        return result.succeeded();
    }

    fs::path path_;
    int ran_ = 0, skipped_ = 0;
};

// The document's words, with prefix_{a,b}_suffix expanded.
std::set<std::string> wordsOf(const std::string& text) {
    std::set<std::string> words;
    static const std::regex word(R"([A-Za-z_][A-Za-z0-9_]*(?:\{[A-Za-z0-9_,]+\}[A-Za-z0-9_]*)?)");
    for (auto it = std::sregex_iterator(text.begin(), text.end(), word); it != std::sregex_iterator(); ++it) {
        const std::string w = it->str();
        const auto open = w.find('{');
        if (open == std::string::npos) {
            words.insert(w);
            continue;
        }
        const auto close = w.find('}');
        for (const auto& choice : split(w.substr(open + 1, close - open - 1), ',')) {
            words.insert(w.substr(0, open) + choice + w.substr(close + 1));
        }
    }
    return words;
}

void expectNamed(const std::set<std::string>& documented, const std::set<std::string>& names, const char* where) {
    std::string missing;
    for (const auto& n : names) {
        if (!documented.count(n)) {
            missing += " " + n;
        }
    }
    EXPECT_TRUE(missing.empty()) << "docs/api.md does not name these of " << where << ":" << missing;
}

std::set<std::string> matches(const std::string& text, const std::string& pattern) {
    std::set<std::string> found;
    const std::regex re(pattern);
    for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it) {
        found.insert((*it)[1].str());
    }
    return found;
}

// Free functions, and public member functions and fields of the classes, of a C++ header written in
// this project's style: declarations start at the first column, members are indented by four spaces,
// and access labels are at the indentation of the class. `namespace detail` is not public.
std::set<std::string> publicNames(const fs::path& header) {
    std::set<std::string> names;
    std::ifstream in(header);
    std::string line, cls;
    bool isPublic = false, inDetail = false;
    static const std::regex open(R"(^(class|struct) (\w+)[^;]*\{\s*$)");
    static const std::regex function(R"(^(?!using |template|namespace |class |struct |enum )[A-Za-z_][\w:<>,&* ]*?\b(\w+)\()");
    static const std::regex method(R"(^    [\w:<>][\w:<>,&* ]*?\b(\w+)\()");
    static const std::regex field(R"(^    [\w:<>][\w:<>,&* ]* (\w+)(?: = [^;]+|\{[^;]*\})?;)");
    std::smatch m;
    while (std::getline(in, line)) {
        if (line == "namespace detail {") {
            inDetail = true;
        } else if (line == "} // namespace detail") {
            inDetail = false;
        }
        if (inDetail) {
            continue;
        }
        if (cls.empty() && std::regex_search(line, m, function)) {
            names.insert(m[1].str());
        } else if (std::regex_search(line, m, open)) {
            cls = m[2].str();
            isPublic = m[1].str() == "struct";
        } else if (line == "public:") {
            isPublic = true;
        } else if (line == "private:" || line == "protected:") {
            isPublic = false;
        } else if (line == "};") {
            cls.clear();
        } else if (!cls.empty() && isPublic && line.rfind("    using ", 0) != 0 &&
                   (std::regex_search(line, m, method) || std::regex_search(line, m, field))) {
            const std::string name = m[1].str();
            if (name != cls && name != "impl" && name != "operator") {
                names.insert(name);
            }
        }
    }
    return names;
}

// Public names of the Python package: functions, classes and their methods, and what install() adds
// to Connection and QueryResult. install itself, and the function behind the method to_pyg, are not.
std::set<std::string> pythonPublicNames(const fs::path& file) {
    std::set<std::string> names;
    std::ifstream in(file);
    std::string line;
    bool inClass = false;
    static const std::regex function(R"(^def ([a-z]\w*)\()");
    static const std::regex cls(R"(^class ([A-Za-z]\w*))");
    static const std::regex method(R"(^    def ([a-z]\w*)\()");
    static const std::regex added(R"(^    (?:connection|result)\.([a-z]\w*) = )");
    std::smatch m;
    while (std::getline(in, line)) {
        if (std::regex_search(line, m, cls)) {
            names.insert(m[1].str());
            inClass = true;
        } else if (!line.empty() && line[0] != ' ') {
            inClass = false;
            if (std::regex_search(line, m, function) && m[1].str() != "install" && m[1].str() != "result_to_pyg") {
                names.insert(m[1].str());
            }
        } else if ((inClass && std::regex_search(line, m, method)) || std::regex_search(line, m, added)) {
            names.insert(m[1].str());
        }
    }
    return names;
}

TEST(DocsCoverage, api) {
    const fs::path root = CREEKDB_DOCS_ROOT;
    const auto documented = wordsOf(readWhole(root / "docs" / "api.md"));
    expectNamed(documented, matches(readWhole(root / "include/creekdb/creekdb_c.h"), R"(CREEKDB_C_API [^;(]*?\b(creekdb_\w+)\()"),
        "include/creekdb/creekdb_c.h");
    for (const char* header : {"creekdb.h", "temporal_stream.h", "diagnostics.h", "graph_export.h", "dlpack_export.h",
             "workload_replay.h", "udf.h"}) {
        expectNamed(documented, publicNames(root / "include/creekdb" / header), header);
    }
    const std::string binding = readWhole(root / "tools/python/creekdb_python.cpp");
    std::set<std::string> names = matches(binding, R"(\.def(?:_prop_ro|_prop_rw|_static)?\(\s*"([a-z]\w*)\")");
    for (const auto& n : matches(binding, R"(\bm\.def\(\s*"([a-z]\w*)\")")) {
        names.insert(n);
    }
    for (const auto& n : matches(binding, R"(nb::class_<\w+>\(m, "([A-Za-z]\w*)\")")) {
        names.insert(n);
    }
    expectNamed(documented, names, "the Python binding");
    for (const auto& entry : fs::directory_iterator(root / "tools/python/creekdb")) {
        if (entry.path().extension() == ".py") {
            expectNamed(documented, pythonPublicNames(entry.path()), entry.path().filename().c_str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    const fs::path docs = fs::path(CREEKDB_DOCS_ROOT) / "docs";
    std::string path = CREEKDB_DOCS_COMPILER_DIR ":" CREEKDB_DOCS_SHELL_DIR ":";
    path += std::getenv("PATH") ? std::getenv("PATH") : "";
    setenv("PATH", path.c_str(), 1);
#ifdef CREEKDB_DOCS_PYTHON
    setenv("PYTHONPATH", CREEKDB_DOCS_PYTHON_PATH, 1);
#endif
    std::vector<fs::path> documents;
    for (const auto& entry : fs::directory_iterator(docs)) {
        if (entry.path().extension() == ".md") {
            documents.push_back(entry.path());
        }
    }
    std::sort(documents.begin(), documents.end());
    for (const auto& document : documents) {
        std::string name = document.stem().string();
        std::replace(name.begin(), name.end(), '-', '_');
        ::testing::RegisterTest("Docs", name.c_str(), nullptr, nullptr, document.c_str(), 1,
            [document]() -> ::testing::Test* { return new DocTest(document); });
    }
    return RUN_ALL_TESTS();
}
