#pragma once

#include <cstdint>
#include <string>

#include "common/gpu.h"

namespace creekdb::datetime {

constexpr int64_t MICROS_PER_SECOND = 1'000'000;
constexpr int64_t MICROS_PER_DAY = 86'400 * MICROS_PER_SECOND;

struct CivilDate {
    int64_t year;
    uint32_t month; // 1..12
    uint32_t day;   // 1..31
};

// Proleptic Gregorian calendar (H. Hinnant's algorithms); valid for the whole int32 day range.
GG_HD int64_t daysFromCivil(int64_t y, uint32_t m, uint32_t d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const auto yoe = static_cast<uint32_t>(y - era * 400);
    const uint32_t doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
    const uint32_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

GG_HD CivilDate civilFromDays(int64_t z) {
    z += 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const auto doe = static_cast<uint32_t>(z - era * 146097);
    const uint32_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400;
    const uint32_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const uint32_t mp = (5 * doy + 2) / 153;
    const uint32_t d = doy - (153 * mp + 2) / 5 + 1;
    const uint32_t m = mp < 10 ? mp + 3 : mp - 9;
    return CivilDate{y + (m <= 2), m, d};
}

// Floor division, so that times before 1970 map to the right day.
GG_HD int64_t floorDiv(int64_t a, int64_t b) {
    return a / b - ((a % b != 0) && ((a < 0) != (b < 0)));
}

// "2024-02-29"
std::string formatDate(int32_t days);
// "2024-02-29 13:05:09" or "2024-02-29 13:05:09.25" (fraction without trailing zeros)
std::string formatTimestamp(int64_t micros);
// Same with nanosecond precision.
std::string formatTimestampNanos(int64_t nanos);
// "1 year 2 months 3 days 04:05:06.5"; zero parts are left out, "00:00:00" when all are zero
std::string formatInterval(int32_t months, int32_t days, int64_t micros);

} // namespace creekdb::datetime
