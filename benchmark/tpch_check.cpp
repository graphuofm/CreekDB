// tpch_check: how many of the 22 TPC-H queries run on the relational path (node tables joined on
// property equality) and give the right answer. Standard answers come from DuckDB running the
// official SQL on the same generated data.
//
//   tpch_check gen <dir> [scale factor]    dbgen with DuckDB's tpch extension (INSTALL needs the
//                                          network once): <dir>/tpch.duckdb, <dir>/parquet/*.parquet,
//                                          <dir>/expected/qNN.tsv
//   tpch_check load <dir> <queries> [options]
//                                          creates <dir>/db from <queries>/schema.cypher + copy.cypher
//   tpch_check run <dir> <queries> [options] [qNN ...]
//                                          each query in its own process; one result line per query,
//                                          the rows we returned in <dir>/out/<name>.actual.tsv and
//                                          the differences in <dir>/out/<name>.diff
//   options: --gpu-memory <bytes or 4GiB>  (default 4GiB)   --timeout <seconds> (default 600)
//            --tolerance <relative>        (default 1e-6)   --out <directory> (default <dir>/out)
//
// Verdicts: ok (same rows in the same order), order (same rows, other order: look at the ties in the
// sort keys), wrong, error <message>, timeout, crash <signal>. Timings are whatever the GPU was doing
// at the time; they are not benchmarks.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "duckdb.h"
#include "creekdb/creekdb.h"

namespace fs = std::filesystem;

namespace {

struct Options {
    uint64_t gpuMemory = 4ULL << 30;
    int timeoutSeconds = 600;
    double tolerance = 1e-6;
    std::string out;
    std::vector<std::string> names;
};

[[noreturn]] void die(const std::string& message) {
    std::cerr << "tpch_check: " << message << "\n";
    std::exit(2);
}

std::string readFile(const fs::path& path) {
    std::ifstream in(path);
    if (!in) {
        die("cannot read " + path.string());
    }
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

uint64_t parseBytes(const std::string& text) {
    char* end = nullptr;
    const double number = std::strtod(text.c_str(), &end);
    const std::string unit(end);
    double scale = 1;
    if (unit == "KiB" || unit == "K") {
        scale = 1ULL << 10;
    } else if (unit == "MiB" || unit == "M") {
        scale = 1ULL << 20;
    } else if (unit == "GiB" || unit == "G") {
        scale = 1ULL << 30;
    } else if (!unit.empty()) {
        die("bad size " + text);
    }
    return static_cast<uint64_t>(number * scale);
}

// ---------------------------------------------------------------------------------------------
// DuckDB: data and standard answers

void duckRun(duckdb_connection con, const std::string& sql, std::ostream* rows = nullptr) {
    duckdb_result result;
    if (duckdb_query(con, sql.c_str(), &result) != DuckDBSuccess) {
        const std::string error = duckdb_result_error(&result);
        duckdb_destroy_result(&result);
        die("DuckDB: " + sql + ": " + error);
    }
    if (rows != nullptr) {
        const idx_t numColumns = duckdb_column_count(&result);
        const idx_t numRows = duckdb_row_count(&result);
        for (idx_t r = 0; r < numRows; ++r) {
            for (idx_t c = 0; c < numColumns; ++c) {
                char* value = duckdb_value_varchar(&result, c, r);
                *rows << (c > 0 ? "\t" : "") << (value != nullptr ? value : "NULL");
                duckdb_free(value);
            }
            *rows << "\n";
        }
    }
    duckdb_destroy_result(&result);
}

std::string queryName(int number) {
    char name[8];
    std::snprintf(name, sizeof(name), "q%02d", number);
    return name;
}

int generate(const fs::path& dir, const std::string& scaleFactor) {
    fs::create_directories(dir / "parquet");
    fs::create_directories(dir / "expected");
    const std::string file = (dir / "tpch.duckdb").string();
    duckdb_database database;
    duckdb_connection con;
    if (duckdb_open(file.c_str(), &database) != DuckDBSuccess || duckdb_connect(database, &con) != DuckDBSuccess) {
        die("cannot open " + file);
    }
    duckRun(con, "INSTALL tpch");
    duckRun(con, "LOAD tpch");
    duckRun(con, "CALL dbgen(sf=" + scaleFactor + ")");
    for (const char* table : {"region", "nation", "part", "supplier", "partsupp", "customer", "orders", "lineitem"}) {
        duckRun(con, std::string("COPY ") + table + " TO '" + (dir / "parquet" / table).string() + ".parquet' (FORMAT PARQUET)");
    }
    for (int q = 1; q <= 22; ++q) {
        std::ofstream rows(dir / "expected" / (queryName(q) + ".tsv"));
        duckRun(con, "PRAGMA tpch(" + std::to_string(q) + ")", &rows);
    }
    duckdb_disconnect(&con);
    duckdb_close(&database);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Comparison

using Row = std::vector<std::string>;

bool parseNumber(const std::string& text, double& out) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    out = std::strtod(text.c_str(), &end);
    return end == text.c_str() + text.size();
}

bool cellEqual(const std::string& expected, const std::string& actual, double tolerance) {
    if (expected == actual) {
        return true;
    }
    double e, a;
    if (!parseNumber(expected, e) || !parseNumber(actual, a)) {
        return false;
    }
    return std::fabs(e - a) <= tolerance * std::max(1.0, std::fabs(e));
}

bool rowEqual(const Row& expected, const Row& actual, double tolerance) {
    if (expected.size() != actual.size()) {
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!cellEqual(expected[i], actual[i], tolerance)) {
            return false;
        }
    }
    return true;
}

// Rows are grouped by their non-numeric cells so that large results do not cost n^2.
std::string matchKey(const Row& row) {
    std::string key;
    double ignored;
    for (const auto& cell : row) {
        if (!parseNumber(cell, ignored)) {
            key += cell;
            key += '\t';
        }
    }
    return key;
}

std::vector<Row> readRows(const fs::path& path) {
    std::vector<Row> rows;
    std::ifstream in(path);
    if (!in) {
        die("cannot read " + path.string());
    }
    std::string line;
    while (std::getline(in, line)) {
        Row row;
        std::stringstream cells(line);
        std::string cell;
        while (std::getline(cells, cell, '\t')) {
            row.push_back(cell);
        }
        if (!line.empty() && line.back() == '\t') {
            row.emplace_back();
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

std::string joinRow(const Row& row) {
    std::string text;
    for (size_t i = 0; i < row.size(); ++i) {
        text += (i > 0 ? "\t" : "") + row[i];
    }
    return text;
}

// "ok", "order" or "wrong"; `diff` says why when not ok.
std::string compareRows(const std::vector<Row>& expected, const std::vector<Row>& actual, double tolerance,
    std::string& diff) {
    std::ostringstream out;
    out << "expected " << expected.size() << " rows, got " << actual.size() << "\n";
    bool ordered = expected.size() == actual.size();
    size_t listed = 0;
    for (size_t i = 0; ordered && i < expected.size(); ++i) {
        ordered = rowEqual(expected[i], actual[i], tolerance);
    }
    if (ordered) {
        return "ok";
    }
    // Same rows in another order?
    std::map<std::string, std::vector<size_t>> byKey;
    for (size_t i = 0; i < expected.size(); ++i) {
        byKey[matchKey(expected[i])].push_back(i);
    }
    std::vector<bool> used(expected.size(), false);
    size_t unmatchedActual = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        bool found = false;
        auto bucket = byKey.find(matchKey(actual[i]));
        if (bucket != byKey.end()) {
            for (size_t e : bucket->second) {
                if (!used[e] && rowEqual(expected[e], actual[i], tolerance)) {
                    used[e] = true;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            ++unmatchedActual;
            if (listed++ < 20) {
                out << "+ row " << i << ": " << joinRow(actual[i]) << "\n";
            }
        }
    }
    size_t unmatchedExpected = 0;
    listed = 0;
    for (size_t e = 0; e < expected.size(); ++e) {
        if (!used[e]) {
            ++unmatchedExpected;
            if (listed++ < 20) {
                out << "- row " << e << ": " << joinRow(expected[e]) << "\n";
            }
        }
    }
    if (unmatchedActual == 0 && unmatchedExpected == 0) {
        for (size_t i = 0, shown = 0; i < expected.size() && shown < 20; ++i) {
            if (!rowEqual(expected[i], actual[i], tolerance)) {
                out << "row " << i << ": expected " << joinRow(expected[i]) << "\n       got      " << joinRow(actual[i]) << "\n";
                ++shown;
            }
        }
    } else {
        out << unmatchedExpected << " expected rows missing, " << unmatchedActual << " rows not expected\n";
    }
    diff = out.str();
    return unmatchedActual == 0 && unmatchedExpected == 0 ? "order" : "wrong";
}

// ---------------------------------------------------------------------------------------------
// Our engine

creekdb::SystemConfig configFor(const Options& options, bool readOnly) {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = options.gpuMemory;
    config.readOnly = readOnly;
    return config;
}

int load(const fs::path& dir, const fs::path& queries, const Options& options) {
    const std::string schema = readFile(queries / "schema.cypher");
    const std::string copy = readFile(queries / "copy.cypher");
    fs::remove_all(dir / "db");
    const fs::path databasePath = fs::absolute(dir) / "db";
    fs::current_path(dir / "parquet");
    creekdb::Database database(databasePath.string(), configFor(options, false));
    creekdb::Connection connection(&database);
    for (const std::string* text : {&schema, &copy}) {
        auto result = connection.query(*text);
        for (creekdb::QueryResult* r = result.get(); r != nullptr; r = r->getNextResult()) {
            if (!r->isSuccess()) {
                die(r->getErrorMessage());
            }
            if (r->getNumRows() == 1 && r->getNumColumns() == 1) {
                std::cout << r->getValue(0, 0).toString() << "\n";
            }
        }
    }
    return 0;
}

// One line on stdout (which is a pipe to the parent): verdict, compile ms, execute ms, wall ms,
// number of rows, message.
int runOne(const fs::path& dir, const fs::path& queries, const std::string& name, const Options& options) {
    alarm(static_cast<unsigned>(options.timeoutSeconds));
    const std::string text = readFile(queries / (name + ".cypher"));
    const auto expected = readRows(dir / "expected" / (name + ".tsv"));
    std::string verdict = "error", message;
    double compileMs = -1, executeMs = -1, wallMs = -1;
    size_t numRows = 0;
    try {
        creekdb::Database database((dir / "db").string(), configFor(options, true));
        creekdb::Connection connection(&database);
        const auto start = std::chrono::steady_clock::now();
        auto result = connection.query(text);
        if (!result->isSuccess()) {
            message = result->getErrorMessage();
        } else {
            std::vector<Row> actual;
            std::ofstream rows(fs::path(options.out) / (name + ".actual.tsv"));
            for (uint64_t r = 0; r < result->getNumRows(); ++r) {
                Row row;
                for (uint64_t c = 0; c < result->getNumColumns(); ++c) {
                    const creekdb::Value value = result->getValue(r, c);
                    row.push_back(value.isNull() ? "NULL" : value.toString());
                }
                rows << joinRow(row) << "\n";
                actual.push_back(std::move(row));
            }
            wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            compileMs = result->getCompileTimeMs();
            executeMs = result->getExecutionTimeMs();
            numRows = actual.size();
            std::string diff;
            verdict = compareRows(expected, actual, options.tolerance, diff);
            std::ofstream(fs::path(options.out) / (name + ".diff")) << diff;
        }
    } catch (const std::exception& e) {
        message = e.what();
    }
    std::replace(message.begin(), message.end(), '\n', ' ');
    std::replace(message.begin(), message.end(), '\t', ' ');
    std::printf("%s\t%.1f\t%.1f\t%.1f\t%zu\t%s\n", verdict.c_str(), compileMs, executeMs, wallMs, numRows, message.c_str());
    std::fflush(stdout);
    // Leave without running destructors of globals: the parent only reads the line above.
    _exit(0);
}

std::string readAll(int fd) {
    std::string text;
    char buffer[4096];
    ssize_t n;
    while ((n = read(fd, buffer, sizeof(buffer))) > 0) {
        text.append(buffer, static_cast<size_t>(n));
    }
    return text;
}

// The parent never touches the GPU, so every child gets a fresh CUDA context and a crash in one
// query cannot affect the next one.
int run(const fs::path& dir, const fs::path& queries, Options options) {
    if (options.out.empty()) {
        options.out = (dir / "out").string();
    }
    fs::create_directories(options.out);
    if (options.names.empty()) {
        for (int q = 1; q <= 22; ++q) {
            if (fs::exists(queries / (queryName(q) + ".cypher"))) {
                options.names.push_back(queryName(q));
            }
        }
    }
    std::printf("query\tverdict\tcompile_ms\texecute_ms\twall_ms\trows\texpected_rows\tmessage\n");
    std::map<std::string, int> counts;
    for (const auto& name : options.names) {
        int fds[2];
        if (pipe(fds) != 0) {
            die("pipe failed");
        }
        std::fflush(stdout);
        const pid_t child = fork();
        if (child == 0) {
            close(fds[0]);
            dup2(fds[1], STDOUT_FILENO);
            close(fds[1]);
            return runOne(dir, queries, name, options);
        }
        close(fds[1]);
        std::string line = readAll(fds[0]);
        close(fds[0]);
        int status = 0;
        waitpid(child, &status, 0);
        const size_t expectedRows = readRows(dir / "expected" / (name + ".tsv")).size();
        std::string verdict;
        if (WIFSIGNALED(status)) {
            verdict = WTERMSIG(status) == SIGALRM ? std::string("timeout") : "crash " + std::to_string(WTERMSIG(status));
            std::printf("%s\t%s\t\t\t\t\t%zu\t\n", name.c_str(), verdict.c_str(), expectedRows);
        } else {
            verdict = line.substr(0, line.find('\t'));
            if (!line.empty() && line.back() == '\n') {
                line.pop_back();
            }
            // Insert the expected row count before the message.
            const size_t lastTab = line.rfind('\t');
            std::printf("%s\t%s\t%zu\t%s\n", name.c_str(), line.substr(0, lastTab).c_str(), expectedRows,
                lastTab == std::string::npos ? "" : line.substr(lastTab + 1).c_str());
        }
        std::fflush(stdout);
        ++counts[verdict.substr(0, verdict.find(' '))];
    }
    for (const auto& [verdict, count] : counts) {
        std::printf("# %s: %d\n", verdict.c_str(), count);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() < 2) {
        die("usage: tpch_check gen|load|run <dir> ... (see benchmark/tpch_check.cpp)");
    }
    const std::string command = args[0];
    const fs::path dir = fs::absolute(args[1]);
    if (command == "gen") {
        return generate(dir, args.size() > 2 ? args[2] : "1");
    }
    if (args.size() < 3) {
        die("missing query directory");
    }
    const fs::path queries = fs::absolute(args[2]);
    Options options;
    for (size_t i = 3; i < args.size(); ++i) {
        const auto value = [&]() -> const std::string& {
            if (++i >= args.size()) {
                die("missing value after " + args[i - 1]);
            }
            return args[i];
        };
        if (args[i] == "--gpu-memory") {
            options.gpuMemory = parseBytes(value());
        } else if (args[i] == "--timeout") {
            options.timeoutSeconds = std::stoi(value());
        } else if (args[i] == "--tolerance") {
            options.tolerance = std::stod(value());
        } else if (args[i] == "--out") {
            options.out = value();
        } else {
            options.names.push_back(args[i]);
        }
    }
    if (command == "load") {
        return load(dir, queries, options);
    }
    if (command == "run") {
        return run(dir, queries, options);
    }
    die("unknown command " + command);
}
