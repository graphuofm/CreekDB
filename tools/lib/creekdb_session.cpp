#include "creekdb_session.h"

#include <chrono>
#include <cstdlib>

namespace creekdb::check {

uint64_t testGpuMemoryLimit() {
    uint64_t limit = uint64_t{1} << 30;
    if (const char* env = std::getenv("CREEKDB_TEST_GPU_MEMORY")) {
        limit = std::strtoull(env, nullptr, 10);
    }
    return std::min(limit, uint64_t{2} << 30);
}

static std::string errorKindOf(const std::string& message) {
    // Messages read "<Kind> error: ...".
    auto pos = message.find(" error:");
    return pos == std::string::npos || pos > 40 ? "" : message.substr(0, pos);
}

ResultTable toResultTable(QueryResult& result) {
    if (!result.isSuccess()) {
        const auto& message = result.getErrorMessage();
        return ResultTable::error(errorKindOf(message), message);
    }
    ResultTable table;
    table.columns = result.getColumnNames();
    const uint64_t rows = result.getNumRows(), cols = result.getNumColumns();
    table.rows.reserve(rows);
    for (uint64_t r = 0; r < rows; r++) {
        Row row;
        row.reserve(cols);
        for (uint64_t c = 0; c < cols; c++) {
            row.push_back(cellFromValue(result.getValue(r, c)));
        }
        table.rows.push_back(std::move(row));
    }
    table.compileMs = result.getCompileTimeMs();
    table.executeMs = result.getExecutionTimeMs();
    return table;
}

template<typename F>
static ResultTable guarded(F&& f) {
    try {
        return f();
    } catch (const Exception& e) {
        return ResultTable::error(errorKindName(e.kind()), e.what());
    } catch (const std::exception& e) {
        return ResultTable::error("EXCEPTION", e.what());
    }
}

CreekdbSession::CreekdbSession(std::string path, uint64_t gpuMemoryLimit)
    : path_(std::move(path)), gpuMemoryLimit_(gpuMemoryLimit) {
    open();
}

CreekdbSession::~CreekdbSession() {
    connection_.reset();
    database_.reset();
}

void CreekdbSession::open() {
    SystemConfig config;
    config.gpuMemoryLimit = gpuMemoryLimit_;
    database_ = std::make_unique<Database>(path_.empty() ? ":memory:" : path_, config);
    connection_ = std::make_unique<Connection>(database_.get());
}

void CreekdbSession::reopen() {
    connection_.reset();
    database_.reset();
    open();
}

ResultTable CreekdbSession::query(const std::string& statement) {
    return guarded([&] {
        auto r = connection_->query(statement);
        // Several statements in one text: the first failure, else the last result (as the
        // reference shell prints it).
        QueryResult* last = r.get();
        while (last->isSuccess() && last->getNextResult()) {
            last = last->getNextResult();
        }
        return toResultTable(*last);
    });
}

ResultTable CreekdbSession::execute(const std::string& statement, const ParameterMap& parameters) {
    if (parameters.empty()) {
        return query(statement);
    }
    return guarded([&] {
        auto prepared = connection_->prepare(statement);
        if (!prepared->isSuccess()) {
            const auto& m = prepared->getErrorMessage();
            return ResultTable::error(errorKindOf(m), m);
        }
        Parameters p(parameters.begin(), parameters.end());
        auto r = connection_->execute(prepared.get(), p);
        return toResultTable(*r);
    });
}

ResultTable CreekdbSession::executeBatch(const std::string& statement,
    const std::vector<ParameterMap>& sets) {
    return guarded([&] {
        auto prepared = connection_->prepare(statement);
        if (!prepared->isSuccess()) {
            const auto& m = prepared->getErrorMessage();
            return ResultTable::error(errorKindOf(m), m);
        }
        std::vector<Parameters> p;
        for (const auto& s : sets) {
            p.emplace_back(s.begin(), s.end());
        }
        auto r = connection_->executeBatch(prepared.get(), p);
        return toResultTable(*r);
    });
}

} // namespace creekdb::check
