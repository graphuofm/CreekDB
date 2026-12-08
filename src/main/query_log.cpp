#include "main/query_log.h"
#include "common/redact.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/dedup_log.h"
#include "processor/table_function.h"

namespace creekdb::main {

namespace {

constexpr int64_t DEFAULT_SLOW_LOG_MB = 16;

void field(std::string& out, const char* name, const std::string& value) {
    out += ",\"";
    out += name;
    out += "\":";
    dedup::appendJsonString(out, value);
}

void number(std::string& out, const char* name, double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), ",\"%s\":%.3f", name, value);
    out += buf;
}

// A shape is written again only when its time reaches another power of two.
uint64_t slowId(const QueryRecord& r) {
    const int bucket = r.totalMs < 1 ? 0 : 1 + static_cast<int>(std::log2(r.totalMs));
    return dedup::fnv1a(dedup::shapeOf(r.query) + "|" + std::to_string(bucket));
}

} // namespace

std::string utcNowMs() {
    const auto now = std::chrono::system_clock::now();
    const auto t = std::chrono::system_clock::to_time_t(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[40];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tm);
    char out[48];
    std::snprintf(out, sizeof(out), "%s.%03dZ", buf, static_cast<int>(ms));
    return out;
}

void QueryLog::add(QueryRecord record, size_t historySize, const std::string& slowLogPath, const std::string& data) {
    record.query = dedup::clipped(redactSecrets(record.query), MAX_TEXT);
    record.parameters = dedup::clipped(record.parameters, MAX_TEXT);
    record.error = dedup::clipped(redactSecrets(record.error), MAX_TEXT);
    {
        std::lock_guard lock(mutex_);
        record.id = next_++;
        if (historySize > 0) {
            history_.push_back(record);
        }
        while (history_.size() > historySize) {
            history_.pop_front();
        }
    }
    if (record.slow && !slowLogPath.empty()) {
        appendSlowQuery(slowLogPath, record, data);
    }
}

std::vector<QueryRecord> QueryLog::history() const {
    std::lock_guard lock(mutex_);
    return {history_.begin(), history_.end()};
}

void QueryLog::clear() {
    std::lock_guard lock(mutex_);
    history_.clear();
}

bool appendSlowQuery(const std::string& path, const QueryRecord& r, const std::string& data) {
    const int64_t limit = dedup::limitBytes("CREEKDB_SLOW_QUERY_LOG_MAX_MB", DEFAULT_SLOW_LOG_MB);
    if (limit <= 0) {
        return false;
    }
    std::string line = "{\"time\":";
    dedup::appendJsonString(line, r.start);
    number(line, "ms", r.totalMs);
    number(line, "compile_ms", r.compileMs);
    number(line, "execution_ms", r.executionMs);
    line += ",\"rows\":" + std::to_string(r.rows);
    line += std::string(",\"success\":") + (r.success ? "true" : "false");
    field(line, "query", dedup::clipped(r.query, QueryLog::MAX_TEXT));
    field(line, "parameters", dedup::clipped(r.parameters, QueryLog::MAX_TEXT));
    field(line, "error", dedup::clipped(r.error, QueryLog::MAX_TEXT));
    field(line, "data", dedup::clipped(data, QueryLog::MAX_TEXT));
    line += "}\n";
    // Several connections and processes may write: the file is locked, and when someone else rotated it
    // between our open and our lock, opened again.
    for (int attempt = 0; attempt < 4; attempt++) {
        int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) {
            return false;
        }
        flock(fd, LOCK_EX);
        struct stat byFd{}, byName{};
        fstat(fd, &byFd);
        if (stat(path.c_str(), &byName) != 0 || byName.st_ino != byFd.st_ino || byName.st_dev != byFd.st_dev) {
            flock(fd, LOCK_UN);
            close(fd);
            continue;
        }
        if (byFd.st_size > 0 && byFd.st_size + static_cast<off_t>(line.size()) > limit) {
            // Rotation: the full file becomes <path>.1, whose older records are dropped. The new file starts
            // empty, so dedup::firstTime starts its .seen over.
            const bool moved = std::rename(path.c_str(), (path + ".1").c_str()) == 0;
            flock(fd, LOCK_UN);
            close(fd);
            if (!moved) {
                return false;
            }
            continue;
        }
        bool written = false;
        if (dedup::firstTime(path, slowId(r))) {
            const char* p = line.data();
            size_t left = line.size();
            while (left > 0) {
                auto n = write(fd, p, left);
                if (n <= 0) {
                    break;
                }
                p += n;
                left -= static_cast<size_t>(n);
            }
            written = left == 0;
        }
        flock(fd, LOCK_UN);
        close(fd);
        return written;
    }
    return false;
}

namespace {

const bool registered = [] {
    using processor::BoundTableFunction;
    using processor::Schema;
    using processor::TableFunction;
    using processor::TableFunctionContext;
    processor::registerTableFunction(TableFunction{"QUERY_HISTORY", 0, 0,
        [](const std::vector<Value>&, const TableFunctionContext& ctx) {
            Schema s;
            s.add("id", TypeID::INT64);
            s.add("start", TypeID::STRING);
            s.add("query", TypeID::STRING);
            s.add("parameters", TypeID::STRING);
            s.add("ms", TypeID::DOUBLE);
            s.add("compile_ms", TypeID::DOUBLE);
            s.add("execution_ms", TypeID::DOUBLE);
            s.add("rows", TypeID::INT64);
            s.add("success", TypeID::BOOL);
            s.add("error", TypeID::STRING);
            s.add("slow", TypeID::BOOL);
            std::vector<std::vector<Value>> rows;
            if (ctx.database) {
                for (const auto& r : ctx.database->get<QueryLog>("query_log")->history()) {
                    rows.push_back({Value(static_cast<int64_t>(r.id)), Value(r.start), Value(r.query), Value(r.parameters),
                        Value(r.totalMs), Value(r.compileMs), Value(r.executionMs), Value(static_cast<int64_t>(r.rows)),
                        Value(r.success), r.error.empty() ? Value::null(TypeID::STRING) : Value(r.error), Value(r.slow)});
                }
            }
            return processor::constantTableFunction("QUERY_HISTORY", std::move(s), std::move(rows));
        }});
    processor::registerTableFunction(TableFunction{"CLEAR_QUERY_HISTORY", 0, 0,
        [](const std::vector<Value>&, const TableFunctionContext& ctx) {
            BoundTableFunction f;
            f.name = "CLEAR_QUERY_HISTORY";
            f.estimatedRows = 0;
            auto* database = ctx.database;
            f.produce = [database](processor::ExecContext&) {
                if (database) {
                    database->get<QueryLog>("query_log")->clear();
                }
                return Chunk{std::make_unique<cudf::table>(), {}, {}};
            };
            return f;
        }});
    return true;
}();

} // namespace

} // namespace creekdb::main
