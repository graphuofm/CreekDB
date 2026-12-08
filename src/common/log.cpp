#include "common/log.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace creekdb {

namespace {

std::atomic<int> currentLevel{-1}; // -1: not decided yet, CREEKDB_LOG_LEVEL decides
std::mutex sinkMutex;              // also keeps messages apart
LogSink& sink() {
    static LogSink s;
    return s;
}

int resolveLevel() {
    int level = currentLevel.load(std::memory_order_relaxed);
    if (level >= 0) {
        return level;
    }
    LogLevel parsed = LogLevel::Warn;
    const char* text = std::getenv("CREEKDB_LOG_LEVEL");
    const bool bad = text != nullptr && *text != '\0' && !parseLogLevel(text, parsed);
    level = static_cast<int>(parsed);
    int expected = -1;
    if (currentLevel.compare_exchange_strong(expected, level) && bad) {
        log::write(LogLevel::Warn, "client", std::string("CREEKDB_LOG_LEVEL=") + text +
                                                 " is not a log level; using warn (trace, debug, info, warn, "
                                                 "error, off).");
    }
    return currentLevel.load(std::memory_order_relaxed);
}

} // namespace

void setLogLevel(LogLevel level) {
    currentLevel = static_cast<int>(level);
}

LogLevel getLogLevel() {
    return static_cast<LogLevel>(resolveLevel());
}

const char* logLevelName(LogLevel level) {
    switch (level) {
    case LogLevel::Trace: return "trace";
    case LogLevel::Debug: return "debug";
    case LogLevel::Info: return "info";
    case LogLevel::Warn: return "warn";
    case LogLevel::Error: return "error";
    case LogLevel::Off: return "off";
    }
    return "unknown";
}

bool parseLogLevel(std::string_view text, LogLevel& level) {
    std::string lower;
    for (char c : text) {
        lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    for (LogLevel l : {LogLevel::Trace, LogLevel::Debug, LogLevel::Info, LogLevel::Warn, LogLevel::Error, LogLevel::Off}) {
        if (lower == logLevelName(l)) {
            level = l;
            return true;
        }
    }
    return false;
}

void setLogSink(LogSink s) {
    std::lock_guard lock(sinkMutex);
    sink() = std::move(s);
}

namespace log {

bool enabled(LogLevel level) {
    return level != LogLevel::Off && static_cast<int>(level) >= resolveLevel();
}

void write(LogLevel level, const char* component, const std::string& message) {
    // A-18: the sink runs outside the lock, so it may call setLogSink (or log) itself and a slow
    // sink holds up only its own thread.
    LogSink current;
    {
        std::lock_guard lock(sinkMutex);
        current = sink();
    }
    if (current) {
        try {
            current(level, component, message);
        } catch (...) {
            // A logger's failure must not change what the engine does.
        }
        return;
    }
    std::string upper = logLevelName(level);
    for (char& c : upper) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    // A-17: one message is one line; statement text in it cannot forge a second one.
    std::string line;
    line.reserve(message.size());
    for (char c : message) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '\n') {
            line += "\\n";
        } else if (c == '\r') {
            line += "\\r";
        } else if ((u < 0x20 && c != '\t') || u == 0x7F) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", u);
            line += buf;
        } else {
            line += c;
        }
    }
    std::fprintf(stderr, "[creekdb %s %s] %s\n", upper.c_str(), component, line.c_str());
}

} // namespace log

} // namespace creekdb
