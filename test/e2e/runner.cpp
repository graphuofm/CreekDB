// Runs the end-to-end test files test/e2e/cases/*.e2e (format: tools/lib/e2e_file.h) through the
// client API. Every case is one gtest test <file>.<case> (ctest: e2e.<file>.<case>); each starts
// from a fresh database loaded with the file's dataset and setup statements.
//
//   e2e_runner [--gtest_filter=<file>.<case>] [gtest options]
//
// Environment: CREEKDB_E2E_CASES overrides the directory of .e2e files, CREEKDB_LADYBUG_ROOT the
// LadybugDB checkout used for "dataset ladybug:<dir>" (default: the reference corpus, see
// test/support/ref_corpus.h; cases whose dataset is missing skip), CREEKDB_TEST_GPU_MEMORY the
// device memory cap (default 1 GiB).
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <memory>

#include "e2e_file.h"
#include "creekdb_session.h"
#include "process.h"
#include "ref_corpus.h"
#include "result.h"

namespace fs = std::filesystem;
using namespace creekdb;
using namespace creekdb::check;

namespace {

std::string env(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return v && *v ? v : fallback;
}

std::vector<Row> expectedRows(const std::vector<std::string>& lines, size_t first, size_t ncols) {
    std::vector<Row> rows;
    for (size_t i = first; i < lines.size(); i++) {
        Row row;
        for (const auto& cell : splitRow(lines[i], ncols)) {
            row.push_back(parseCell(cell, "NULL"));
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

std::string columnList(const std::vector<std::string>& names) {
    std::string s;
    for (size_t i = 0; i < names.size(); i++) {
        s += (i ? "|" : "") + names[i];
    }
    return s;
}

class E2ECaseTest : public ::testing::Test {
public:
    E2ECaseTest(std::shared_ptr<const E2EFile> file, size_t index)
        : file_(std::move(file)), index_(index) {}

    void TestBody() override;

private:
    // Runs one execution with the step's timeout and checks its answer time (within=MS).
    template<typename F>
    ResultTable timed(CreekdbSession& session, const E2EStep& step, F&& run) {
        if (step.timeoutMs) {
            session.connection().setQueryTimeout(step.timeoutMs);
        }
        auto start = std::chrono::steady_clock::now();
        ResultTable r = run();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (step.timeoutMs) {
            session.connection().setQueryTimeout(0);
        }
        if (step.withinMs > 0) {
            EXPECT_LE(ms, step.withinMs) << "answer took " << ms << " ms: " << step.text;
        }
        return r;
    }
    void runQuery(CreekdbSession& session, const E2EStep& step);
    void runBatch(CreekdbSession& session, const E2EStep& step);
    void checkExpected(const ResultTable& r, const E2EStep& step);

    std::shared_ptr<const E2EFile> file_;
    size_t index_;
};

void E2ECaseTest::checkExpected(const ResultTable& r, const E2EStep& step) {
    size_t first = 0;
    if (step.checkColumnNames) {
        ASSERT_FALSE(step.expected.empty()) << "colnames needs a header line";
        EXPECT_EQ(columnList(r.columns), step.expected[0]) << "column names";
        first = 1;
    }
    if (!step.hasExpected) {
        return;
    }
    auto expected = expectedRows(step.expected, first, r.columns.size());
    CompareOptions options;
    options.ordered = step.ordered;
    options.tolerance = step.tolerance;
    options.maxDiffRows = 20;
    auto outcome = compareRows(expected, r.rows, options, "expected", "actual");
    EXPECT_TRUE(outcome.equal) << step.text << "\n" << outcome.diff;
}

void E2ECaseTest::runQuery(CreekdbSession& session, const E2EStep& step) {
    ResultTable r = timed(session, step, [&] { return session.execute(step.text, step.parameters); });
    ASSERT_TRUE(r.ok) << step.text << "\n" << r.errorMessage;
    checkExpected(r, step);
    // repeat=N: identical results every time (TS-G08), compared without tolerance.
    for (int k = 1; k < step.repeat; k++) {
        ResultTable again = session.execute(step.text, step.parameters);
        ASSERT_TRUE(again.ok) << "run " << k << ": " << again.errorMessage;
        CompareOptions strict;
        strict.ordered = step.ordered;
        strict.tolerance = Tolerance{0, 0};
        auto outcome = compareRows(r.rows, again.rows, strict, "run 0", "run " + std::to_string(k));
        EXPECT_TRUE(outcome.equal) << "result changed between runs\n" << outcome.diff;
    }
}

void E2ECaseTest::runBatch(CreekdbSession& session, const E2EStep& step) {
    ResultTable batch = session.executeBatch(step.text, step.parameterSets);
    ASSERT_TRUE(batch.ok) << step.text << "\n" << batch.errorMessage;
    ASSERT_FALSE(batch.columns.empty());
    EXPECT_EQ(batch.columns[0], "q") << "a batch result starts with the column q";
    checkExpected(batch, step);
    // The batch equals the N single executions, set by set.
    std::vector<std::vector<Row>> perSet(step.parameterSets.size());
    for (const auto& row : batch.rows) {
        __int128 q = -1;
        ASSERT_FALSE(row.empty());
        ASSERT_TRUE(parseInteger(row[0].text, q)) << "q = " << render(row[0]);
        ASSERT_TRUE(q >= 0 && q < static_cast<__int128>(perSet.size())) << "q out of range";
        perSet[static_cast<size_t>(q)].emplace_back(row.begin() + 1, row.end());
    }
    for (size_t i = 0; i < step.parameterSets.size(); i++) {
        ResultTable single = session.execute(step.text, step.parameterSets[i]);
        ASSERT_TRUE(single.ok) << "single execution " << i << ": " << single.errorMessage;
        CompareOptions options;
        options.ordered = step.ordered;
        options.tolerance = step.tolerance;
        auto outcome = compareRows(single.rows, perSet[i], options, "single execution", "batch");
        EXPECT_TRUE(outcome.equal) << "parameter set " << i << " ("
                                   << describeParameters(step.parameterSets[i])
                                   << "): batch differs from single execution\n"
                                   << outcome.diff;
    }
}

void E2ECaseTest::TestBody() {
    const E2ECase& c = file_->cases[index_];
    const std::string ladybug = env("CREEKDB_LADYBUG_ROOT", refcorpus::ladybugRoot());
    for (const auto& d : file_->datasetDirs) {
        if (d.rfind(ladybug, 0) == 0) {
            CREEKDB_REQUIRE_REF_CORPUS(d); // "dataset ladybug:<dir>"
        }
    }
    std::string data;
    for (const auto& d : file_->datasetDirs) {
        data += (data.empty() ? "" : ", ") + fs::path(d).filename().string() + ": " + d;
    }
    setenv("CREEKDB_LEDGER_DATA", data.empty() ? "e2e setup statements" : data.c_str(), 1);
    std::string dir;
    if (c.needsDisk) {
        dir = uniquePath(fs::temp_directory_path().string(), "creekdb_e2e_", "");
    }
    {
        CreekdbSession session(dir);
        std::vector<std::string> setup;
        for (const auto& d : file_->datasetDirs) {
            auto s = datasetStatements(d, ladybug);
            setup.insert(setup.end(), s.begin(), s.end());
        }
        setup.insert(setup.end(), file_->setup.begin(), file_->setup.end());
        for (const auto& s : setup) {
            ResultTable r = session.query(s);
            ASSERT_TRUE(r.ok) << "setup statement failed: " << s << "\n" << r.errorMessage;
        }
        for (const auto& step : c.steps) {
            SCOPED_TRACE(file_->path + ":" + std::to_string(step.line));
            switch (step.kind) {
            case E2EStep::Kind::RELOAD: session.reopen(); break;
            case E2EStep::Kind::STATEMENT: {
                ResultTable r =
                    timed(session, step, [&] { return session.execute(step.text, step.parameters); });
                if (step.expectError) {
                    EXPECT_FALSE(r.ok) << "expected an error: " << step.text;
                    if (!r.ok && !step.errorKind.empty()) {
                        EXPECT_EQ(normalizeErrorKind(r.errorKind), normalizeErrorKind(step.errorKind))
                            << r.errorMessage;
                    }
                } else {
                    EXPECT_TRUE(r.ok) << step.text << "\n" << r.errorMessage;
                }
                break;
            }
            case E2EStep::Kind::QUERY: runQuery(session, step); break;
            case E2EStep::Kind::BATCH: runBatch(session, step); break;
            }
        }
    }
    if (!dir.empty()) {
        removeAll(dir);
    }
}

class ParseFailure : public ::testing::Test {
public:
    explicit ParseFailure(std::string message) : message_(std::move(message)) {}
    void TestBody() override { FAIL() << message_; }

private:
    std::string message_;
};

} // namespace

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    const std::string casesDir = env("CREEKDB_E2E_CASES", std::string(CREEKDB_E2E_DIR) + "/cases");
    const std::string datasetsDir = std::string(CREEKDB_E2E_DIR) + "/datasets";
    const std::string ladybug = env("CREEKDB_LADYBUG_ROOT", refcorpus::ladybugRoot());
    std::vector<std::string> paths;
    for (const auto& e : fs::directory_iterator(casesDir)) {
        if (e.path().extension() == ".e2e") {
            paths.push_back(e.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());
    for (const auto& path : paths) {
        std::shared_ptr<const E2EFile> file;
        try {
            file = std::make_shared<E2EFile>(parseE2EFile(path, datasetsDir, ladybug));
        } catch (const std::exception& e) {
            std::string name = fs::path(path).stem().string();
            std::string message = e.what();
            ::testing::RegisterTest(name.c_str(), "parse", nullptr, nullptr, path.c_str(), 1,
                [message]() -> ::testing::Test* { return new ParseFailure(message); });
            continue;
        }
        for (size_t i = 0; i < file->cases.size(); i++) {
            ::testing::RegisterTest(file->name.c_str(), file->cases[i].name.c_str(), nullptr,
                nullptr, path.c_str(), file->cases[i].line,
                [file, i]() -> ::testing::Test* { return new E2ECaseTest(file, i); });
        }
    }
    return RUN_ALL_TESTS();
}
