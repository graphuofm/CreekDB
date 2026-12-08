#include <cstdlib>
#include <string>

#include <gtest/gtest.h>

// Linked into every test binary: issue-ledger entries name the test that produced them.
namespace {
class LedgerSourceListener : public ::testing::EmptyTestEventListener {
    void OnTestStart(const ::testing::TestInfo& info) override {
        std::string source = std::string(info.test_suite_name()) + "." + info.name();
        setenv("CREEKDB_LEDGER_SOURCE", source.c_str(), 1);
    }
};

const bool registered = [] {
    ::testing::UnitTest::GetInstance()->listeners().Append(new LedgerSourceListener);
    return true;
}();
} // namespace
