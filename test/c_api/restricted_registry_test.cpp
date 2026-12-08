// Guard for restricted connections (src/main/restricted.h): the table functions they may call are an
// allow-list (TableFunction::restrictedSafe), the scalar functions a deny-list (FN_SIDE_EFFECTS). Both
// lists are pinned here, so a new function fails this test until someone has checked that it reads
// nothing outside the query's own database (no files, network, settings, session or process state)
// and updated the list — or marked it (restrictedSafe = false / FN_SIDE_EFFECTS) instead.
//
// To update the scalar snapshot after review: run this test, it prints the names that differ.
#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "expression/function_registry.h"
#include "creekdb/creekdb.h"
#include "processor/table_function.h"

namespace {

std::set<std::string> readSnapshot(const std::string& path) {
    std::set<std::string> names;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] != '#') {
            names.insert(line);
        }
    }
    return names;
}

std::string diff(const std::set<std::string>& actual, const std::set<std::string>& expected) {
    std::string out;
    for (const auto& n : actual) {
        if (!expected.count(n)) out += "  new (review it): " + n + "\n";
    }
    for (const auto& n : expected) {
        if (!actual.count(n)) out += "  gone: " + n + "\n";
    }
    return out;
}

TEST(RestrictedRegistryTest, TableFunctionsAllowList) {
    // Opening a database registers everything registered lazily.
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = uint64_t{256} << 20;
    creekdb::Database db(":memory:", config);
    std::set<std::string> safe;
    for (const auto* f : creekdb::processor::tableFunctions()) {
        if (f->restrictedSafe) {
            safe.insert(f->name);
        }
    }
    const auto expected = readSnapshot(CREEKDB_RESTRICTED_TABLE_FUNCTIONS);
    EXPECT_TRUE(safe == expected) << "restrictedSafe table functions changed (src/main/restricted.h):\n"
                                  << diff(safe, expected);
}

TEST(RestrictedRegistryTest, ScalarFunctionsWithoutSideEffects) {
    creekdb::SystemConfig config;
    config.gpuMemoryLimit = uint64_t{256} << 20;
    creekdb::Database db(":memory:", config);
    auto& registry = creekdb::FunctionRegistry::instance();
    std::set<std::string> allowed;
    for (const auto& name : registry.scalarNames()) {
        if (!registry.hasSideEffects(name)) {
            allowed.insert(name);
        }
    }
    const auto expected = readSnapshot(CREEKDB_RESTRICTED_SCALARS);
    EXPECT_TRUE(allowed == expected)
        << "scalar functions a restricted connection may call changed; a new one that reaches outside the "
           "query needs FN_SIDE_EFFECTS (src/main/restricted.h), then update "
        << CREEKDB_RESTRICTED_SCALARS << ":\n"
        << diff(allowed, expected);
}

} // namespace
