#include "common/datetime.h"

#include <cstdint>

#include <cstdio>

namespace creekdb::datetime {

std::string formatDate(int32_t days) {
    auto c = civilFromDays(days);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04lld-%02u-%02u", static_cast<long long>(c.year), c.month,
        c.day);
    return buf;
}

static std::string formatTimeOfDay(int64_t micros) {
    const auto seconds = micros / MICROS_PER_SECOND;
    auto fraction = micros % MICROS_PER_SECOND;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02lld:%02lld:%02lld", static_cast<long long>(seconds / 3600),
        static_cast<long long>(seconds / 60 % 60), static_cast<long long>(seconds % 60));
    std::string s = buf;
    if (fraction) {
        std::snprintf(buf, sizeof(buf), "%06lld", static_cast<long long>(fraction));
        std::string f = buf;
        f.erase(f.find_last_not_of('0') + 1);
        s += "." + f;
    }
    return s;
}

std::string formatTimestamp(int64_t micros) {
    // The sentinels of an unbounded period or of a row that predates versioning (V4, P12).
    if (micros == INT64_MIN) {
        return "-infinity";
    }
    if (micros == INT64_MAX) {
        return "infinity";
    }
    const auto days = floorDiv(micros, MICROS_PER_DAY);
    const auto timeOfDay = micros - days * MICROS_PER_DAY;
    return formatDate(static_cast<int32_t>(days)) + " " + formatTimeOfDay(timeOfDay);
}

std::string formatTimestampNanos(int64_t nanos) {
    const auto micros = floorDiv(nanos, 1000);
    const auto subMicro = nanos - micros * 1000;
    auto s = formatTimestamp(micros);
    if (subMicro == 0) {
        return s;
    }
    // Extend the microsecond fraction (possibly absent) to nine digits.
    auto dot = s.find('.', 11);
    std::string fraction = dot == std::string::npos ? "" : s.substr(dot + 1);
    if (dot != std::string::npos) {
        s.erase(dot);
    }
    fraction.append(6 - fraction.size(), '0');
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%03lld", static_cast<long long>(subMicro));
    fraction += buf;
    fraction.erase(fraction.find_last_not_of('0') + 1);
    return s + "." + fraction;
}

std::string formatInterval(int32_t months, int32_t days, int64_t micros) {
    std::string s;
    auto part = [&](int64_t n, const char* unit) {
        if (n == 0) {
            return;
        }
        s += (s.empty() ? "" : " ") + std::to_string(n) + " " + unit + (n == 1 || n == -1 ? "" : "s");
    };
    part(months / 12, "year");
    part(months % 12, "month");
    part(days, "day");
    if (micros != 0 || s.empty()) {
        s += s.empty() ? "" : " ";
        if (micros < 0) {
            s += "-";
            micros = -micros;
        }
        s += formatTimeOfDay(micros);
    }
    return s;
}

} // namespace creekdb::datetime
