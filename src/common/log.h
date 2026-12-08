#pragma once

#include <string>

#include "creekdb/diagnostics.h"

namespace creekdb::log {

bool enabled(LogLevel level);
void write(LogLevel level, const char* component, const std::string& message);

} // namespace creekdb::log

// The message is only built when the level is on: CREEKDB_LOG(Info, "storage", "opened " + path)
#define CREEKDB_LOG(level, component, message)                                                        \
    do {                                                                                           \
        if (::creekdb::log::enabled(::creekdb::LogLevel::level)) {                                       \
            ::creekdb::log::write(::creekdb::LogLevel::level, component, message);                       \
        }                                                                                          \
    } while (0)
