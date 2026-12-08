#pragma once

#include <string>
#include <vector>

namespace creekdb::check {

// Kuzu's end-to-end test files (ladybug/test/test_files/**/*.test), read purely as a corpus of
// queries, datasets and Kuzu's answers:
//   -DATASET CSV tinysnb          (header, before the line "--")
//   -CASE Name
//   -LOG Name
//   -STATEMENT MATCH ... (continued on following lines)
//   -CHECK_ORDER
//   ---- 3 / ---- ok / ---- error / ---- error(regex) / ---- hash
//   <expected rows, '|' separated>
// -DEFINE_STATEMENT_BLOCK / -INSERT_STATEMENT_BLOCK are expanded. Cases using features the
// harness cannot reproduce through a single shell connection get a skip reason.
struct KuzuStep {
    enum class Kind { STATEMENT, RELOAD };
    enum class Expect { NONE, OK, ERROR, ERROR_REGEX, ROWS, HASH, FILE };

    Kind kind = Kind::STATEMENT;
    int line = 0;
    std::string name; // -LOG
    std::string text;
    bool checkOrder = false;
    bool checkColumnNames = false;
    Expect expect = Expect::NONE;
    long expectedCount = -1;
    std::vector<std::string> expected; // rows, or error message lines
};

struct KuzuCase {
    std::string name;
    int line = 0;
    std::vector<KuzuStep> steps;
    std::string skip; // non-empty: why the harness does not run it
};

struct KuzuTestFile {
    std::string path;
    // Directory below ladybug/dataset with schema.cypher and copy.cypher; empty for no dataset.
    std::string dataset;
    std::string datasetFormat; // CSV, PARQUET, NPY, KUZU, ...
    std::string skip;          // whole file skipped
    long bufferPoolBytes = 0;  // -BUFFER_POOL_SIZE: some cases expect out-of-memory errors
    std::vector<KuzuCase> cases;
};

KuzuTestFile parseKuzuTestFile(const std::string& path);

// Statements of a dataset's schema.cypher / copy.cypher: one per non-empty line, ';' optional.
std::vector<std::string> readStatementLines(const std::string& path);

// Replaces every occurrence of `from` with `to`.
std::string replaceAll(std::string s, const std::string& from, const std::string& to);

} // namespace creekdb::check
