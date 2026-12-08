#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "cell.h"
#include "creekdb/value.h"

// Our end-to-end test format (test/e2e/cases/*.e2e). Line oriented; '#' starts a comment line.
//
//   dataset demo                  run datasets/demo/schema.cypher then copy.cypher before each case
//   dataset ladybug:tinysnb       the same from ../ladybug/dataset/tinysnb (COPY paths "dataset/..."
//                                 are made absolute); a local dataset's files may write
//                                 ${DATASET_DIR} for their own directory
//   setup                         more statements, one per line, run before each case ...
//   CREATE NODE TABLE T(id INT64, PRIMARY KEY(id));
//   end                           ... up to this line
//
//   case name                     [A-Za-z0-9_]+; ctest name e2e.<file>.<name>; each case starts
//                                 from a fresh in-memory database with the dataset and setup
//   statement ok                  the following lines up to a blank line are one statement
//   statement error [KIND]        must fail, with ErrorKind KIND (PARSER, BINDER, ...) if given
//   ... [timeout=MS] [within=MS]   on statement and query blocks: run with a query timeout of MS ms;
//                                 require an answer (result or error) within MS ms of wall time
//   param name = <literal>        parameter for the next statement / query / batch only;
//                                 literals: 1, -2.5, 'text', "text", true, false, null,
//                                 [list, ...], date('2024-01-02'), timestamp('2024-01-02 03:04:05')
//   query [ordered] [tol=1e-9] [repeat=N] [colnames]
//   MATCH ... (one or more lines)
//   ----
//   expected rows, one per line, cells separated by '|' as printed by Value::toString() (Kuzu's
//   printing is accepted too: 5.000000, True, [1,2]); NULL means null; values compare by
//   meaning (see cell.h); a blank line ends the block. Without 'ordered' rows are a multiset.
//   'repeat=N' runs the query N times and requires identical results each time (TS-G08);
//   'colnames' makes the first expected line the column names.
//   batch [ordered] [tol=...]     executeBatch over the parameter sets given by the following
//   params a=1, b='x'             'params' lines; then the query, '----' and the expected rows
//   params a=2, b='y'             with the leading column q. The runner also checks that the
//   MATCH ...                     batch equals the N single executions (TS-D20 / batching).
//   ----
//   0|...
//   reload                        closes and reopens the database (needs an on-disk database:
//                                 the case then runs in a temporary directory)
namespace creekdb::check {

using ParameterMap = std::unordered_map<std::string, Value>;

struct E2EStep {
    enum class Kind { STATEMENT, QUERY, BATCH, RELOAD };

    Kind kind = Kind::STATEMENT;
    int line = 0;
    std::string text;
    ParameterMap parameters;
    std::vector<ParameterMap> parameterSets; // BATCH
    bool expectError = false;
    std::string errorKind; // empty: any error
    bool ordered = false;
    bool checkColumnNames = false;
    int repeat = 1;
    // timeout=MS: Connection::setQueryTimeout for this step only (0: none).
    uint64_t timeoutMs = 0;
    // within=MS: the step must return (result or error) within this wall time (TS-G07).
    double withinMs = 0;
    Tolerance tolerance;
    bool hasExpected = false;
    std::vector<std::string> expected;
};

struct E2ECase {
    std::string name;
    int line = 0;
    std::vector<E2EStep> steps;
    bool needsDisk = false; // has a reload step
};

struct E2EFile {
    std::string path;
    std::string name; // file name without .e2e
    // Each entry: a directory holding schema.cypher and copy.cypher.
    std::vector<std::string> datasetDirs;
    std::vector<std::string> setup;
    std::vector<E2ECase> cases;
};

// `datasetsDir`: where local datasets live; `ladybugRoot`: checkout with dataset/.
// Throws std::runtime_error with file:line on malformed input.
E2EFile parseE2EFile(const std::string& path, const std::string& datasetsDir,
    const std::string& ladybugRoot);

// Setup statements of a dataset directory with paths made absolute.
std::vector<std::string> datasetStatements(const std::string& dir, const std::string& ladybugRoot);

// Parses "name = literal" pairs separated by ',' ("a=1, b='x'").
ParameterMap parseParameterList(std::string_view text);
Value parseLiteral(std::string_view text);
std::string describeParameters(const ParameterMap& parameters);

} // namespace creekdb::check
