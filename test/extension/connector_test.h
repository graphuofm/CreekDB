#pragma once

// Shared fixture of the connector extensions' tests (sqlite, duckdb, postgres, ...): a database,
// a connection and the extension statements, through Connection::query.
#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "extension/extension_manager.h"
#include "creekdb/creekdb.h"
#include "parser/parser.h"

namespace creekdb::extension::test {

class ConnectorTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        SystemConfig config;
        config.gpuMemoryLimit = uint64_t{1} << 30;
        database_ = new Database("", config);
        connection_ = new Connection(database_);
        dir_ = std::filesystem::temp_directory_path() / ("creekdb_connector_test_" + std::to_string(getpid()));
        std::filesystem::create_directories(dir_);
        // Connectors read on the host on purpose; keep their ledger entries out of the project's.
        setenv("CREEKDB_ISSUE_LEDGER", (dir_ / "ledger.jsonl").c_str(), 1);
    }
    static void TearDownTestSuite() {
        delete connection_;
        delete database_;
        std::filesystem::remove_all(dir_);
    }

    static std::string run(const std::string& statement) {
        auto r = connection_->query(statement);
        if (!r->isSuccess()) {
            throw std::runtime_error(r->getErrorMessage());
        }
        return r->toString();
    }
    static std::string runError(const std::string& statement) {
        try {
            run(statement);
        } catch (const std::exception& e) {
            return e.what();
        }
        return "<no error>";
    }
    // Rows as text ("NULL" for NULL).
    static std::vector<std::vector<std::string>> rows(const std::string& query) {
        auto r = connection_->query(query);
        EXPECT_TRUE(r->isSuccess()) << query << ": " << r->getErrorMessage();
        std::vector<std::vector<std::string>> out;
        for (uint64_t i = 0; r->isSuccess() && i < r->getNumRows(); ++i) {
            std::vector<std::string> row;
            for (uint64_t c = 0; c < r->getNumColumns(); ++c) {
                const Value v = r->getValue(i, c);
                row.push_back(v.isNull() ? "NULL" : v.toString());
            }
            out.push_back(row);
        }
        return out;
    }
    static std::string error(const std::string& query) {
        auto r = connection_->query(query);
        return r->isSuccess() ? "<no error>" : r->getErrorMessage();
    }

    static inline Database* database_ = nullptr;
    static inline Connection* connection_ = nullptr;
    static inline std::filesystem::path dir_;
};

using Rows = std::vector<std::vector<std::string>>;

} // namespace creekdb::extension::test
