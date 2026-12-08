#pragma once

// Device parsing and formatting of DATE, TIMESTAMP and INTERVAL text. Formats match
// common/datetime.cpp (what Value::toString prints).

#include <cstdint>

#include "common/datetime.h"
#include "expression/detail/strings.cuh"

namespace creekdb::kernels {

constexpr int64_t MICROS_PER_DAY = datetime::MICROS_PER_DAY;
constexpr int64_t MICROS_PER_SECOND = datetime::MICROS_PER_SECOND;

__device__ inline bool isDigit(char c) {
    return c >= '0' && c <= '9';
}

GG_HD bool isLeapYear(int64_t y) {
    return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
}

GG_HD uint32_t daysInMonth(int64_t y, uint32_t m) {
    constexpr uint32_t days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    return m == 2 && isLeapYear(y) ? 29 : days[m - 1];
}

// Reads 1..maxDigits digits.
__device__ inline bool readNumber(const char*& p, const char* end, int maxDigits, int64_t& out) {
    int n = 0;
    out = 0;
    while (p < end && isDigit(*p) && n < maxDigits) {
        out = out * 10 + (*p - '0');
        p++;
        n++;
    }
    return n > 0;
}

// Y-M-D (or Y/M/D) at p; advances p.
__device__ inline bool parseDatePart(const char*& p, const char* end, int64_t& days) {
    int64_t y, m, d;
    if (!readNumber(p, end, 7, y) || p >= end || (*p != '-' && *p != '/')) {
        return false;
    }
    const char sep = *p++;
    if (!readNumber(p, end, 2, m) || p >= end || *p != sep) {
        return false;
    }
    p++;
    if (!readNumber(p, end, 2, d)) {
        return false;
    }
    if (m < 1 || m > 12 || d < 1 || d > daysInMonth(y, static_cast<uint32_t>(m))) {
        return false;
    }
    days = datetime::daysFromCivil(y, static_cast<uint32_t>(m), static_cast<uint32_t>(d));
    return true;
}

__device__ inline bool parseDate(const char* begin, const char* end, int32_t& out) {
    trim(begin, end);
    int64_t days;
    if (!parseDatePart(begin, end, days) || begin != end) {
        return false;
    }
    out = static_cast<int32_t>(days);
    return true;
}

// h:m:s[.fraction]; hours up to maxHourDigits digits.
__device__ inline bool parseTimePart(const char*& p, const char* end, int maxHourDigits,
    int64_t& micros, int fractionDigits = 6) {
    int64_t h, m, s;
    if (!readNumber(p, end, maxHourDigits, h) || p >= end || *p != ':') {
        return false;
    }
    p++;
    if (!readNumber(p, end, 2, m) || p >= end || *p != ':') {
        return false;
    }
    p++;
    if (!readNumber(p, end, 2, s)) {
        return false;
    }
    int64_t fraction = 0;
    if (p < end && *p == '.') {
        p++;
        int digits = 0;
        while (p < end && isDigit(*p)) {
            if (digits < fractionDigits) {
                fraction = fraction * 10 + (*p - '0');
                digits++;
            }
            p++;
        }
        for (; digits < fractionDigits; digits++) {
            fraction *= 10;
        }
    }
    if (m >= 60 || s >= 60) {
        return false;
    }
    const int64_t unit = fractionDigits == 9 ? 1'000'000'000 : MICROS_PER_SECOND;
    micros = ((h * 60 + m) * 60 + s) * unit + fraction;
    return true;
}

// YYYY-MM-DD[( |T)hh:mm:ss[.ffffff]][ ][Z|+hh[:mm]|-hhmm]
// nanos: the result (and the fraction kept) in nanoseconds instead of microseconds.
__device__ inline bool parseTimestamp(const char* begin, const char* end, int64_t& out,
    bool nanos = false) {
    const int64_t perSecond = nanos ? 1'000'000'000 : MICROS_PER_SECOND;
    const int64_t perDay = 86'400 * perSecond;
    trim(begin, end);
    const char* p = begin;
    int64_t days;
    if (!parseDatePart(p, end, days)) {
        return false;
    }
    int64_t micros = 0;
    if (p < end) {
        if (*p != ' ' && *p != 'T' && *p != 't') {
            return false;
        }
        while (p < end && (*p == ' ' || *p == 'T' || *p == 't')) {
            p++;
        }
        if (!parseTimePart(p, end, 2, micros, nanos ? 9 : 6) || micros >= perDay) {
            return false;
        }
        while (p < end && *p == ' ') {
            p++;
        }
        if (p < end) {
            if (*p == 'Z' || *p == 'z') {
                p++;
            } else if (*p == '+' || *p == '-') {
                const int64_t sign = *p == '+' ? 1 : -1;
                p++;
                int64_t hh = 0, mm = 0;
                if (!readNumber(p, end, 2, hh)) {
                    return false;
                }
                if (p < end && *p == ':') {
                    p++;
                }
                if (p < end) {
                    if (!readNumber(p, end, 2, mm)) {
                        return false;
                    }
                }
                if (hh > 23 || mm > 59) {
                    return false;
                }
                micros -= sign * (hh * 3600 + mm * 60) * perSecond;
            }
            if (p != end) {
                return false;
            }
        }
    }
    const __int128 total = static_cast<__int128>(days) * perDay + micros;
    if (total > INT64_MAX || total < INT64_MIN) {
        return false;
    }
    out = static_cast<int64_t>(total);
    return true;
}

struct IntervalParts {
    int32_t months;
    int32_t days;
    int64_t micros;
};

__device__ inline bool unitIs(const char* b, const char* e, const char* a, const char* b2 = nullptr,
    const char* c = nullptr, const char* d = nullptr) {
    return equalsLower(b, e, a) || (b2 && equalsLower(b, e, b2)) || (c && equalsLower(b, e, c)) ||
           (d && equalsLower(b, e, d));
}

// "<number> <unit>"... with an optional "hh:mm:ss[.f]" part, e.g. "1 year 2 days 03:04:05"; every
// part may carry a sign.
__device__ inline bool parseInterval(const char* begin, const char* end, IntervalParts& out) {
    trim(begin, end);
    const char* p = begin;
    double months = 0, days = 0, micros = 0;
    __int128 exactMicros = 0; // whole microseconds stay exact beyond 2^53
    bool any = false;
    while (p < end) {
        while (p < end && *p == ' ') {
            p++;
        }
        if (p >= end) {
            break;
        }
        // Each part has its own sign: PostgreSQL's "-1 days -02:00:00".
        double sign = 1;
        if (*p == '-' || *p == '+') {
            sign = *p == '-' ? -1 : 1;
            p++;
        }
        // Time part?
        const char* q = p;
        while (q < end && isDigit(*q)) {
            q++;
        }
        if (q < end && *q == ':' && q > p) {
            int64_t t;
            if (!parseTimePart(p, end, 9, t)) {
                return false;
            }
            exactMicros += sign < 0 ? -static_cast<__int128>(t) : static_cast<__int128>(t);
            any = true;
            continue;
        }
        // Number.
        int64_t whole = 0;
        double fraction = 0;
        if (!readNumber(p, end, 18, whole)) {
            return false;
        }
        if (p < end && *p == '.') {
            p++;
            double scale = 0.1;
            while (p < end && isDigit(*p)) {
                fraction += (*p - '0') * scale;
                scale /= 10;
                p++;
            }
        }
        const double v = sign * (static_cast<double>(whole) + fraction);
        while (p < end && *p == ' ') {
            p++;
        }
        const char* u = p;
        while (p < end && ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z'))) {
            p++;
        }
        // A unit ends at a space or at the end: "30 minutes20 seconds" is malformed.
        if (u == p || (p < end && *p != ' ')) {
            return false;
        }
        // Time units with a whole number of them.
        const int64_t unitMicros = unitIs(u, p, "hour", "hours", "h", "hr") || unitIs(u, p, "hrs") ? 3600000000
                                   : unitIs(u, p, "minute", "minutes", "min", "mins") || unitIs(u, p, "m") ? 60000000
                                   : unitIs(u, p, "second", "seconds", "sec", "secs") || unitIs(u, p, "s") ? 1000000
                                   : unitIs(u, p, "millisecond", "milliseconds", "ms", "msec") || unitIs(u, p, "msecs") ? 1000
                                   : unitIs(u, p, "microsecond", "microseconds", "us", "usec") || unitIs(u, p, "usecs") ? 1
                                                                                                                       : 0;
        if (unitMicros > 0) {
            const __int128 part = static_cast<__int128>(whole) * unitMicros;
            exactMicros += sign < 0 ? -part : part;
            micros += sign * fraction * static_cast<double>(unitMicros);
        } else if (unitIs(u, p, "year", "years", "y", "yr")) {
            months += v * 12;
        } else if (unitIs(u, p, "yrs")) {
            months += v * 12;
        } else if (unitIs(u, p, "month", "months", "mon", "mons")) {
            months += v;
        } else if (unitIs(u, p, "quarter", "quarters")) {
            months += v * 3;
        } else if (unitIs(u, p, "day", "days", "d")) {
            days += v;
        } else if (unitIs(u, p, "week", "weeks", "w")) {
            days += v * 7;
        } else if (unitIs(u, p, "decade", "decades")) {
            months += v * 120;
        } else if (unitIs(u, p, "century", "centuries")) {
            months += v * 1200;
        } else if (unitIs(u, p, "millennium", "millennia", "millenniums")) {
            months += v * 12000;
        } else {
            return false;
        }
        any = true;
    }
    if (!any) {
        return false;
    }
    // Fractions cascade: months -> days (30 per month), days -> microseconds.
    const double wholeMonths = trunc(months);
    days += (months - wholeMonths) * 30;
    const double wholeDays = trunc(days);
    micros += (days - wholeDays) * 86400e6;
    if (fabs(wholeMonths) > 2147483647.0 || fabs(wholeDays) > 2147483647.0 || fabs(micros) > 9.2e18) {
        return false;
    }
    exactMicros += llround(micros);
    if (exactMicros > INT64_MAX || exactMicros < INT64_MIN) {
        return false;
    }
    out.months = static_cast<int32_t>(wholeMonths);
    out.days = static_cast<int32_t>(wholeDays);
    out.micros = static_cast<int64_t>(exactMicros);
    return true;
}

// Writes `v` zero-padded to `width` digits (C printf "%0*lld" semantics incl. the sign).
__device__ inline int writePadded(char* out, int64_t v, int width) {
    char tmp[24];
    const bool negative = v < 0;
    uint64_t mag = negative ? 0 - static_cast<uint64_t>(v) : static_cast<uint64_t>(v);
    char* start = writeDigitsBackward(tmp + sizeof(tmp), mag);
    int digits = static_cast<int>(tmp + sizeof(tmp) - start);
    int n = 0;
    if (negative) {
        out[n++] = '-';
        width--;
    }
    for (int k = digits; k < width; k++) {
        out[n++] = '0';
    }
    for (int k = 0; k < digits; k++) {
        out[n++] = start[k];
    }
    return n;
}

__device__ inline int writeInt(char* out, int64_t v) {
    return writePadded(out, v, 1);
}

// "2024-02-29"
__device__ inline int formatDate(char* out, int64_t days) {
    auto c = datetime::civilFromDays(days);
    int n = writePadded(out, c.year, 4);
    out[n++] = '-';
    n += writePadded(out + n, c.month, 2);
    out[n++] = '-';
    n += writePadded(out + n, c.day, 2);
    return n;
}

// "13:05:09" or "13:05:09.25"; hours are not wrapped.
__device__ inline int formatTimeOfDay(char* out, int64_t micros) {
    const int64_t seconds = micros / MICROS_PER_SECOND;
    int64_t fraction = micros % MICROS_PER_SECOND;
    int n = writePadded(out, seconds / 3600, 2);
    out[n++] = ':';
    n += writePadded(out + n, seconds / 60 % 60, 2);
    out[n++] = ':';
    n += writePadded(out + n, seconds % 60, 2);
    if (fraction) {
        out[n++] = '.';
        int digits = 6;
        while (fraction % 10 == 0) {
            fraction /= 10;
            digits--;
        }
        n += writePadded(out + n, fraction, digits);
    }
    return n;
}

// "2024-02-29 13:05:09.123456789" (fraction trimmed), like datetime::formatTimestampNanos.
__device__ inline int formatTimestampNanos(char* out, int64_t nanos) {
    const int64_t perDay = int64_t{86'400} * 1'000'000'000;
    const int64_t days = datetime::floorDiv(nanos, perDay);
    const int64_t ofDay = nanos - days * perDay;
    int n = formatDate(out, days);
    out[n++] = ' ';
    const int64_t seconds = ofDay / 1'000'000'000;
    int64_t fraction = ofDay % 1'000'000'000;
    n += writePadded(out + n, seconds / 3600, 2);
    out[n++] = ':';
    n += writePadded(out + n, seconds / 60 % 60, 2);
    out[n++] = ':';
    n += writePadded(out + n, seconds % 60, 2);
    if (fraction) {
        out[n++] = '.';
        int digits = 9;
        while (fraction % 10 == 0) {
            fraction /= 10;
            digits--;
        }
        n += writePadded(out + n, fraction, digits);
    }
    return n;
}

__device__ inline int formatTimestamp(char* out, int64_t micros) {
    const int64_t days = datetime::floorDiv(micros, MICROS_PER_DAY);
    int n = formatDate(out, days);
    out[n++] = ' ';
    n += formatTimeOfDay(out + n, micros - days * MICROS_PER_DAY);
    return n;
}

__device__ inline int writeLiteral(char* out, const char* s) {
    int n = 0;
    while (s[n]) {
        out[n] = s[n];
        n++;
    }
    return n;
}

// "1 year 2 months 3 days 04:05:06.5"; "00:00:00" when everything is zero.
__device__ inline int formatInterval(char* out, int32_t months, int32_t days, int64_t micros) {
    int n = 0;
    auto part = [&](int64_t v, const char* unit) {
        if (v == 0) {
            return;
        }
        if (n) {
            out[n++] = ' ';
        }
        n += writeInt(out + n, v);
        out[n++] = ' ';
        n += writeLiteral(out + n, unit);
        if (v != 1 && v != -1) {
            out[n++] = 's';
        }
    };
    part(months / 12, "year");
    part(months % 12, "month");
    part(days, "day");
    if (micros != 0 || n == 0) {
        if (n) {
            out[n++] = ' ';
        }
        if (micros < 0) {
            out[n++] = '-';
            micros = -micros;
        }
        n += formatTimeOfDay(out + n, micros);
    }
    return n;
}

} // namespace creekdb::kernels

// ---------------------------------------------------------------------------------------------
// INTERVAL operands and results.

#include <cudf/column/column_factories.hpp>
#include <cudf/structs/structs_column_view.hpp>

namespace creekdb::kernels {

struct IntervalIn {
    In<int8_t> parent; // validity only
    In<int32_t> months, days;
    In<int64_t> micros;

    __device__ bool valid(cudf::size_type i) const {
        return parent.valid(i) && months.valid(i) && days.valid(i) && micros.valid(i);
    }
    __device__ IntervalParts operator[](cudf::size_type i) const {
        return IntervalParts{months[i], days[i], micros[i]};
    }
};

inline IntervalIn intervalIn(const Operand& op) {
    IntervalIn in;
    if (op.isConstant()) {
        const auto& v = op.value();
        const bool valid = !v.isNull();
        in.parent = inConstant<int8_t>(valid, 0);
        in.months = inConstant<int32_t>(valid, valid ? v.children()[0].get<int32_t>() : 0);
        in.days = inConstant<int32_t>(valid, valid ? v.children()[1].get<int32_t>() : 0);
        in.micros = inConstant<int64_t>(valid, valid ? v.children()[2].get<int64_t>() : 0);
        return in;
    }
    auto view = op.view();
    in.parent = inColumn<int8_t>(view);
    in.parent.data = nullptr;
    cudf::structs_column_view s(view);
    in.months = inColumn<int32_t>(s.get_sliced_child(0, gpu::stream()));
    in.days = inColumn<int32_t>(s.get_sliced_child(1, gpu::stream()));
    in.micros = inColumn<int64_t>(s.get_sliced_child(2, gpu::stream()));
    return in;
}

// INTERVAL column from f(i, IntervalParts&) -> valid.
template<typename F>
std::unique_ptr<cudf::column> makeIntervals(cudf::size_type n, F f) {
    auto months = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32}, n,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto days = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32}, n,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto micros = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::DURATION_MICROSECONDS},
        n, cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* m = months->mutable_view().data<int32_t>();
    auto* d = days->mutable_view().data<int32_t>();
    auto* u = micros->mutable_view().data<int64_t>();
    auto [mask, nulls] = makeValidity(n, [=] __device__(cudf::size_type i) {
        IntervalParts p{0, 0, 0};
        const bool valid = f(i, p);
        m[i] = valid ? p.months : 0;
        d[i] = valid ? p.days : 0;
        u[i] = valid ? p.micros : 0;
        return valid;
    });
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::move(months));
    children.push_back(std::move(days));
    children.push_back(std::move(micros));
    return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask), gpu::stream(),
        gpu::memoryResource());
}

// Calendar arithmetic.
GG_HD int64_t addMonthsToDays(int64_t days, int64_t months) {
    auto c = datetime::civilFromDays(days);
    const int64_t total = c.year * 12 + (c.month - 1) + months;
    const int64_t y = datetime::floorDiv(total, 12);
    const auto m = static_cast<uint32_t>(total - y * 12 + 1);
    const uint32_t dim = daysInMonth(y, m);
    return datetime::daysFromCivil(y, m, c.day < dim ? c.day : dim);
}

// Day of week, 0 = Sunday.
GG_HD int dayOfWeek(int64_t days) {
    return static_cast<int>(((days + 4) % 7 + 7) % 7);
}

// ISO 8601 week number (weeks start on Monday; week 1 holds the year's first Thursday).
GG_HD int isoWeek(int64_t days) {
    const int dow = (dayOfWeek(days) + 6) % 7; // 0 = Monday
    const int64_t thursday = days - dow + 3;
    const auto c = datetime::civilFromDays(thursday);
    const int64_t jan1 = datetime::daysFromCivil(c.year, 1, 1);
    return static_cast<int>((thursday - jan1) / 7 + 1);
}

} // namespace creekdb::kernels
