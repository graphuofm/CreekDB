#pragma once

#include <array>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <sys/wait.h>

#include <gtest/gtest.h>
#include <unistd.h>

#include "creekdb/creekdb.h"

namespace apitest {

inline creekdb::SystemConfig config() {
    creekdb::SystemConfig c;
    c.gpuMemoryLimit = uint64_t{1} << 30; // tests stay small: the GPU may be shared
    return c;
}

// A directory that goes away with the test.
class TempDir {
public:
    explicit TempDir(const std::string& name) {
        path = (std::filesystem::path(::testing::TempDir()) / ("creekdb_api_" + name + "_" + std::to_string(getpid()))).string();
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
    std::string path;
};

// Rows of a statement that must succeed, as QueryResult::toString gives them.
inline std::string rows(creekdb::Connection& c, const std::string& query) {
    auto r = c.query(query);
    EXPECT_TRUE(r->isSuccess()) << query << "\n" << r->getErrorMessage();
    return r->isSuccess() ? r->toString() : "";
}

inline std::string error(creekdb::Connection& c, const std::string& query) {
    auto r = c.query(query);
    EXPECT_FALSE(r->isSuccess()) << query;
    return r->getErrorMessage();
}

struct RunResult {
    int exitCode = -1;
    std::string output; // stdout and stderr
};

// Runs a shell command line.
inline RunResult run(const std::string& command) {
    RunResult result;
    std::unique_ptr<FILE, int (*)(FILE*)> pipe(popen((command + " 2>&1").c_str(), "r"), pclose);
    std::array<char, 4096> buffer;
    while (pipe) {
        const size_t n = fread(buffer.data(), 1, buffer.size(), pipe.get());
        if (n == 0) {
            break;
        }
        result.output.append(buffer.data(), n);
    }
    const int status = pclose(pipe.release());
    result.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return result;
}

inline bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

} // namespace apitest
