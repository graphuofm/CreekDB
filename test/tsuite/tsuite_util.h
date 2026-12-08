#pragma once

// Shared pieces of the spec test suites (guide/06 TS-T, TS-D, TS-C, TS-G; guide/10 TS-V): an engine
// behind creekdb::Connection, scratch directories, and a failure archive. Every suite goes through the
// public client API; the oracles are R1 and the models in test/temporal/reference, or the reference
// shell (a black box).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "creekdb/creekdb.h"
#include "creekdb_session.h"

namespace creekdb::tsuite {

using Rows = std::vector<std::string>;

inline Rows sorted(Rows r) {
    std::sort(r.begin(), r.end());
    return r;
}

// A directory removed when this goes out of scope.
class Scratch {
public:
    explicit Scratch(const std::string& name) {
        static int counter = 0;
        path_ = (std::filesystem::temp_directory_path() /
                 ("creekdb_ts_" + name + "_" + std::to_string(::getpid()) + "_" + std::to_string(counter++)))
                    .string();
        std::filesystem::create_directories(path_);
    }
    ~Scratch() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    const std::string& path() const { return path_; }
    std::string file(const std::string& name) const { return path_ + "/" + name; }

private:
    std::string path_;
};

inline void writeText(const std::string& path, const std::string& text) {
    std::ofstream(path) << text;
}

struct Outcome {
    bool ok = false;
    std::string error;
    Rows rows;
};

inline std::string rowText(QueryResult& r, uint64_t row) {
    std::string s;
    for (uint64_t c = 0; c < r.getNumColumns(); c++) {
        s += (c ? "|" : "") + r.getValue(row, c).toString();
    }
    return s;
}

inline Outcome outcomeOf(QueryResult& r) {
    Outcome o;
    o.ok = r.isSuccess();
    if (!o.ok) {
        o.error = r.getErrorMessage();
        return o;
    }
    // Rows reach the host on first access; a failure there (TS-G06) is the statement failing.
    try {
        for (uint64_t i = 0; i < r.getNumRows(); i++) {
            o.rows.push_back(rowText(r, i));
        }
    } catch (const std::exception& ex) {
        o.ok = false;
        o.error = ex.what();
        o.rows.clear();
    }
    return o;
}

// A database and one connection; the device memory cap comes from check::testGpuMemoryLimit.
class Engine {
public:
    explicit Engine(const std::string& path = ":memory:", uint64_t gpuMemory = check::testGpuMemoryLimit()) {
        open(path, gpuMemory);
    }
    void open(const std::string& path, uint64_t gpuMemory = check::testGpuMemoryLimit()) {
        conn_.reset();
        db_.reset();
        SystemConfig config;
        config.gpuMemoryLimit = gpuMemory;
        db_ = std::make_unique<Database>(path, config);
        conn_ = std::make_unique<Connection>(db_.get());
    }
    void close() {
        conn_.reset();
        db_.reset();
    }
    Outcome attempt(const std::string& text) {
        auto r = conn_->query(text);
        return outcomeOf(*r);
    }
    // Rows of a statement that must succeed (a failed gtest assertion otherwise).
    Rows rows(const std::string& text) {
        auto o = attempt(text);
        EXPECT_TRUE(o.ok) << text << "\n" << o.error;
        return o.rows;
    }
    void run(const std::string& text) { rows(text); }
    Database& database() { return *db_; }
    Connection& connection() { return *conn_; }

private:
    std::unique_ptr<Database> db_;
    std::unique_ptr<Connection> conn_;
};

// The suites run as shards that each fit ctest's 900 s limit: one test per database or batch of graphs,
// named Shards/... (quick integration skips "Shard"). The parameter -1 is the small instance Small/...: the
// same path on a few inputs, under a minute, for quick integration.
// CREEKDB_TS_SEED_OFFSET moves all the seeds, so a nightly run covers new ground with the same tests.
class TsShard : public ::testing::TestWithParam<int> {
protected:
    static int64_t seedOffset() {
        const char* v = std::getenv("CREEKDB_TS_SEED_OFFSET");
        return v ? std::atoll(v) : 0;
    }
    bool small() const { return GetParam() < 0; }
    int64_t shard() const { return (small() ? 0 : GetParam()) + seedOffset(); }
    int sized(int full, int smallSize) const { return small() ? smallSize : full; }
};

// Where mismatching inputs are kept ("不同的图自动存档", TS-T02, TS-D03).
inline std::string archiveDir() {
    if (const char* d = std::getenv("CREEKDB_TS_ARCHIVE")) {
        return d;
    }
#ifdef CREEKDB_TS_ARCHIVE_DIR
    return CREEKDB_TS_ARCHIVE_DIR;
#else
    return (std::filesystem::temp_directory_path() / "creekdb_ts_archive").string();
#endif
}

// Writes one failure to the archive and returns the file's path.
inline std::string archive(const std::string& suite, const std::string& content) {
    const auto dir = std::filesystem::path(archiveDir()) / suite;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    int n = 0;
    std::filesystem::path p;
    do {
        p = dir / ("case_" + std::to_string(::getpid()) + "_" + std::to_string(n++) + ".txt");
    } while (std::filesystem::exists(p));
    std::ofstream(p) << content;
    return p.string();
}

inline std::string joinRows(const Rows& rows, size_t limit = 40) {
    std::ostringstream os;
    for (size_t i = 0; i < rows.size() && i < limit; i++) {
        os << "  " << rows[i] << "\n";
    }
    if (rows.size() > limit) {
        os << "  ... " << rows.size() - limit << " more\n";
    }
    return os.str();
}

// The first few rows present in one side only.
inline std::string rowDiff(const Rows& want, const Rows& got, size_t limit = 12) {
    Rows a = sorted(want), b = sorted(got), onlyA, onlyB;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(onlyA));
    std::set_difference(b.begin(), b.end(), a.begin(), a.end(), std::back_inserter(onlyB));
    std::ostringstream os;
    os << "expected " << want.size() << " rows, got " << got.size() << "\nonly expected:\n"
       << joinRows(onlyA, limit) << "only got:\n" << joinRows(onlyB, limit);
    return os.str();
}

} // namespace creekdb::tsuite
