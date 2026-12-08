// FN-DAT, FN-TSF, FN-INT, EXP-12: date / timestamp / interval functions and arithmetic.

#include <cudf/copying.hpp>
#include <cudf/strings/string_view.cuh>

#include "common/cudf_types.h"
#include "expression/detail/datetime.cuh"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/strings.cuh"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

using kernels::IntervalParts;
constexpr int64_t DAY = kernels::MICROS_PER_DAY;

// ---------------------------------------------------------------------------------------------
// Part specifiers ('year', 'month', ...)

enum Part : int {
    P_YEAR, P_MONTH, P_DAY, P_DECADE, P_CENTURY, P_MILLENNIUM, P_QUARTER, P_WEEK, P_HOUR,
    P_MINUTE, P_SECOND, P_MILLISECOND, P_MICROSECOND, P_INVALID
};

GG_HD bool sameLower(const char* s, int n, const char* lit) {
    int i = 0;
    for (; i < n; i++) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        if (lit[i] == 0 || c != lit[i]) {
            return false;
        }
    }
    return lit[i] == 0;
}

GG_HD int parsePart(const char* s, int n) {
    struct Name {
        const char* name;
        int part;
    };
    const Name names[] = {{"year", P_YEAR}, {"years", P_YEAR}, {"y", P_YEAR}, {"yr", P_YEAR},
        {"yrs", P_YEAR}, {"month", P_MONTH}, {"months", P_MONTH}, {"mon", P_MONTH},
        {"mons", P_MONTH}, {"day", P_DAY}, {"days", P_DAY}, {"d", P_DAY}, {"decade", P_DECADE},
        {"decades", P_DECADE}, {"century", P_CENTURY}, {"centuries", P_CENTURY},
        {"millennium", P_MILLENNIUM}, {"millennia", P_MILLENNIUM},
        {"millenniums", P_MILLENNIUM}, {"quarter", P_QUARTER}, {"quarters", P_QUARTER},
        {"week", P_WEEK}, {"weeks", P_WEEK}, {"w", P_WEEK}, {"hour", P_HOUR}, {"hours", P_HOUR},
        {"h", P_HOUR}, {"hr", P_HOUR}, {"hrs", P_HOUR}, {"minute", P_MINUTE},
        {"minutes", P_MINUTE}, {"min", P_MINUTE}, {"mins", P_MINUTE}, {"m", P_MINUTE},
        {"second", P_SECOND}, {"seconds", P_SECOND}, {"sec", P_SECOND}, {"secs", P_SECOND},
        {"s", P_SECOND}, {"millisecond", P_MILLISECOND}, {"milliseconds", P_MILLISECOND},
        {"ms", P_MILLISECOND}, {"msec", P_MILLISECOND}, {"msecs", P_MILLISECOND},
        {"microsecond", P_MICROSECOND}, {"microseconds", P_MICROSECOND}, {"us", P_MICROSECOND},
        {"usec", P_MICROSECOND}, {"usecs", P_MICROSECOND}};
    for (const auto& nm : names) {
        if (sameLower(s, n, nm.name)) {
            return nm.part;
        }
    }
    return P_INVALID;
}

// The part argument: a constant parsed on the host, or a column parsed per row.
struct PartIn {
    int constantPart = P_INVALID;
    bool constant = true;
    bool constantValid = true;
    kernels::StrIn column;

    __device__ bool get(cudf::size_type i, int& part) const {
        if (constant) {
            part = constantPart;
            return constantValid;
        }
        if (!column.valid(i)) {
            return false;
        }
        auto s = column[i];
        part = parsePart(s.data(), s.size_bytes());
        return true;
    }
};

struct PartArg {
    PartIn in;
};

PartArg partArg(const Operand& op) {
    PartArg a;
    if (op.isConstant()) {
        if (op.value().isNull()) {
            a.in.constantValid = false;
            return a;
        }
        const auto& s = op.value().str();
        a.in.constantPart = parsePart(s.data(), static_cast<int>(s.size()));
        if (a.in.constantPart == P_INVALID) {
            throw ConversionException("Unrecognized interval specifier string: " + s + ".");
        }
        return a;
    }
    a.in.constant = false;
    a.in.column = kernels::strColumn(op.view());
    return a;
}

[[noreturn]] void badPart(const Operand& op, int64_t row) {
    throw ConversionException("Unrecognized interval specifier string: " + operandText(op, row) + ".");
}

// ---------------------------------------------------------------------------------------------
// DATE_PART / DATE_TRUNC

__device__ int64_t centuryOf(int64_t y) {
    return y > 0 ? (y - 1) / 100 + 1 : y / 100 - 1;
}
__device__ int64_t millenniumOf(int64_t y) {
    return y > 0 ? (y - 1) / 1000 + 1 : y / 1000 - 1;
}

__device__ bool timePart(int part, int64_t days, int64_t timeOfDay, int64_t& out) {
    auto c = datetime::civilFromDays(days);
    switch (part) {
    case P_YEAR: out = c.year; return true;
    case P_MONTH: out = c.month; return true;
    case P_DAY: out = c.day; return true;
    case P_DECADE: out = datetime::floorDiv(c.year, 10); return true;
    case P_CENTURY: out = centuryOf(c.year); return true;
    case P_MILLENNIUM: out = millenniumOf(c.year); return true;
    case P_QUARTER: out = (c.month - 1) / 3 + 1; return true;
    case P_WEEK: out = kernels::isoWeek(days); return true;
    case P_HOUR: out = timeOfDay / 3'600'000'000; return true;
    case P_MINUTE: out = timeOfDay / 60'000'000 % 60; return true;
    case P_SECOND: out = timeOfDay / 1'000'000 % 60; return true;
    case P_MILLISECOND: out = timeOfDay % 60'000'000 / 1000; return true;
    case P_MICROSECOND: out = timeOfDay % 60'000'000; return true;
    default: return false;
    }
}

__device__ bool intervalPart(int part, IntervalParts p, int64_t& out) {
    const int64_t years = p.months / 12;
    switch (part) {
    case P_YEAR: out = years; return true;
    case P_MONTH: out = p.months % 12; return true;
    case P_DAY: out = p.days; return true;
    case P_DECADE: out = years / 10; return true;
    case P_CENTURY: out = years / 100; return true;
    case P_MILLENNIUM: out = years / 1000; return true;
    case P_QUARTER: out = p.months % 12 / 3 + 1; return true;
    case P_WEEK: out = p.days / 7; return true;
    case P_HOUR: out = p.micros / 3'600'000'000; return true;
    case P_MINUTE: out = p.micros / 60'000'000 % 60; return true;
    case P_SECOND: out = p.micros / 1'000'000 % 60; return true;
    case P_MILLISECOND: out = p.micros % 60'000'000 / 1000; return true;
    case P_MICROSECOND: out = p.micros % 60'000'000; return true;
    default: return false;
    }
}

// KIND: 0 DATE, 1 TIMESTAMP, 2 INTERVAL
template<int KIND>
std::unique_ptr<cudf::column> datePart(std::vector<Operand>& args, const ExecContext& ec) {
    auto part = partArg(args[0]);
    auto p = part.in;
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    std::unique_ptr<cudf::column> result;
    if constexpr (KIND == 2) {
        auto iv = kernels::intervalIn(args[1]);
        result = kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
            [=] __device__(cudf::size_type i, int64_t& out) {
                int code;
                if (!p.get(i, code) || !iv.valid(i)) {
                    return false;
                }
                if (!intervalPart(code, iv[i], out)) {
                    err.raise(i);
                    return false;
                }
                return true;
            });
    } else {
        using T = std::conditional_t<KIND == 0, int32_t, int64_t>;
        auto x = kernels::in<T>(args[1]);
        result = kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
            [=] __device__(cudf::size_type i, int64_t& out) {
                int code;
                if (!p.get(i, code) || !x.valid(i)) {
                    return false;
                }
                const int64_t v = x[i];
                const int64_t days = KIND == 0 ? v : datetime::floorDiv(v, DAY);
                const int64_t tod = KIND == 0 ? 0 : v - days * DAY;
                if (!timePart(code, days, tod, out)) {
                    err.raise(i);
                    return false;
                }
                return true;
            });
    }
    if (auto e = flag.check()) {
        badPart(args[0], e->row);
    }
    return result;
}

__device__ bool truncate(int part, int64_t days, int64_t tod, int64_t& outDays, int64_t& outTod) {
    auto c = datetime::civilFromDays(days);
    outDays = days;
    outTod = 0;
    auto ymd = [](int64_t y, uint32_t m) { return datetime::daysFromCivil(y, m, 1); };
    switch (part) {
    case P_YEAR: outDays = ymd(c.year, 1); return true;
    case P_MONTH: outDays = ymd(c.year, c.month); return true;
    case P_DAY: return true;
    case P_DECADE: outDays = ymd(datetime::floorDiv(c.year, 10) * 10, 1); return true;
    case P_CENTURY: outDays = ymd(datetime::floorDiv(c.year, 100) * 100, 1); return true;
    case P_MILLENNIUM: outDays = ymd(datetime::floorDiv(c.year, 1000) * 1000, 1); return true;
    case P_QUARTER: outDays = ymd(c.year, (c.month - 1) / 3 * 3 + 1); return true;
    case P_WEEK: outDays = days - (kernels::dayOfWeek(days) + 6) % 7; return true;
    case P_HOUR: outTod = tod / 3'600'000'000 * 3'600'000'000; return true;
    case P_MINUTE: outTod = tod / 60'000'000 * 60'000'000; return true;
    case P_SECOND: outTod = tod / 1'000'000 * 1'000'000; return true;
    case P_MILLISECOND: outTod = tod / 1000 * 1000; return true;
    case P_MICROSECOND: outTod = tod; return true;
    default: return false;
    }
}

template<int KIND>
std::unique_ptr<cudf::column> dateTrunc(std::vector<Operand>& args, const ExecContext& ec) {
    auto part = partArg(args[0]);
    auto p = part.in;
    using T = std::conditional_t<KIND == 0, int32_t, int64_t>;
    auto x = kernels::in<T>(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<T>(toCudfType(ec.resultType()), ec.numRows,
        [=] __device__(cudf::size_type i, T& out) {
            int code;
            if (!p.get(i, code) || !x.valid(i)) {
                return false;
            }
            const int64_t v = x[i];
            const int64_t days = KIND == 0 ? v : datetime::floorDiv(v, DAY);
            const int64_t tod = KIND == 0 ? 0 : v - days * DAY;
            int64_t d, t;
            if (!truncate(code, days, tod, d, t)) {
                err.raise(i);
                return false;
            }
            out = static_cast<T>(KIND == 0 ? d : d * DAY + t);
            return true;
        });
    if (auto e = flag.check()) {
        badPart(args[0], e->row);
    }
    return result;
}

// ---------------------------------------------------------------------------------------------
// Names, LAST_DAY, MAKE_DATE, CENTURY, epochs

struct NameFormatter {
    kernels::In<int64_t> days;
    bool month;
    __device__ const char* name(cudf::size_type i) const {
        const char* dayNames[] = {"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday"};
        const char* monthNames[] = {"January", "February", "March", "April", "May", "June", "July",
            "August", "September", "October", "November", "December"};
        if (month) {
            return monthNames[datetime::civilFromDays(days[i]).month - 1];
        }
        return dayNames[kernels::dayOfWeek(days[i])];
    }
    __device__ int length(cudf::size_type i) const {
        if (!days.valid(i)) {
            return -1;
        }
        const char* s = name(i);
        int n = 0;
        while (s[n]) {
            n++;
        }
        return n;
    }
    __device__ void write(cudf::size_type i, char* out) const { kernels::writeLiteral(out, name(i)); }
};

// Days of a DATE or TIMESTAMP operand as INT64 (materialized).
template<int KIND>
std::unique_ptr<cudf::column> daysOf(const Operand& arg, cudf::size_type n) {
    using T = std::conditional_t<KIND == 0, int32_t, int64_t>;
    auto x = kernels::in<T>(arg);
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, n,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!x.valid(i)) {
                return false;
            }
            out = KIND == 0 ? static_cast<int64_t>(x[i]) : datetime::floorDiv(x[i], DAY);
            return true;
        });
}

template<int KIND, bool MONTH>
std::unique_ptr<cudf::column> nameOf(std::vector<Operand>& args, const ExecContext& ec) {
    auto days = daysOf<KIND>(args[0], ec.numRows);
    return kernels::makeStrings(ec.numRows, NameFormatter{kernels::inColumn<int64_t>(days->view()), MONTH});
}

template<int KIND>
std::unique_ptr<cudf::column> lastDay(std::vector<Operand>& args, const ExecContext& ec) {
    auto days = daysOf<KIND>(args[0], ec.numRows);
    auto d = kernels::inColumn<int64_t>(days->view());
    return kernels::map<int32_t>(toCudfType(TypeID::DATE), ec.numRows,
        [=] __device__(cudf::size_type i, int32_t& out) {
            if (!d.valid(i)) {
                return false;
            }
            auto c = datetime::civilFromDays(d[i]);
            out = static_cast<int32_t>(datetime::daysFromCivil(c.year, c.month,
                kernels::daysInMonth(c.year, c.month)));
            return true;
        });
}

std::unique_ptr<cudf::column> makeDate(std::vector<Operand>& args, const ExecContext& ec) {
    auto y = kernels::in<int64_t>(args[0]);
    auto m = kernels::in<int64_t>(args[1]);
    auto d = kernels::in<int64_t>(args[2]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<int32_t>(toCudfType(TypeID::DATE), ec.numRows,
        [=] __device__(cudf::size_type i, int32_t& out) {
            if (!y.valid(i) || !m.valid(i) || !d.valid(i)) {
                return false;
            }
            const int64_t yy = y[i], mm = m[i], dd = d[i];
            if (mm < 1 || mm > 12 || dd < 1 || yy < -5'000'000 || yy > 5'000'000 ||
                dd > kernels::daysInMonth(yy, static_cast<uint32_t>(mm))) {
                err.raise(i);
                return false;
            }
            out = static_cast<int32_t>(datetime::daysFromCivil(yy, static_cast<uint32_t>(mm),
                static_cast<uint32_t>(dd)));
            return true;
        });
    if (auto e = flag.check()) {
        throw ConversionException("Date out of range: " + operandText(args[0], e->row) + "-" +
                                  operandText(args[1], e->row) + "-" +
                                  operandText(args[2], e->row) + ".");
    }
    return result;
}

std::unique_ptr<cudf::column> century(std::vector<Operand>& args, const ExecContext& ec) {
    auto x = kernels::in<int64_t>(args[0]);
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!x.valid(i)) {
                return false;
            }
            out = centuryOf(datetime::civilFromDays(datetime::floorDiv(x[i], DAY)).year);
            return true;
        });
}

// EPOCH_MS(ms) -> TIMESTAMP, TO_TIMESTAMP(seconds) -> TIMESTAMP, TO_EPOCH_MS(TIMESTAMP) -> INT64
template<int KIND>
std::unique_ptr<cudf::column> epoch(std::vector<Operand>& args, const ExecContext& ec) {
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    std::unique_ptr<cudf::column> result;
    if constexpr (KIND == 0) {
        auto x = kernels::in<int64_t>(args[0]);
        result = kernels::map<int64_t>(toCudfType(TypeID::TIMESTAMP), ec.numRows,
            [=] __device__(cudf::size_type i, int64_t& out) {
                if (!x.valid(i)) {
                    return false;
                }
                const __int128 v = static_cast<__int128>(x[i]) * 1000;
                if (v > INT64_MAX || v < INT64_MIN) {
                    err.raise(i);
                    return false;
                }
                out = static_cast<int64_t>(v);
                return true;
            });
    } else if constexpr (KIND == 1) {
        auto x = kernels::in<double>(args[0]);
        result = kernels::map<int64_t>(toCudfType(TypeID::TIMESTAMP), ec.numRows,
            [=] __device__(cudf::size_type i, int64_t& out) {
                if (!x.valid(i)) {
                    return false;
                }
                const double v = x[i] * 1e6;
                if (!(v > -9.2233720368547758e18 && v < 9.2233720368547758e18)) {
                    err.raise(i);
                    return false;
                }
                out = static_cast<int64_t>(llround(v));
                return true;
            });
    } else {
        auto x = kernels::in<int64_t>(args[0]);
        result = kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
            [=] __device__(cudf::size_type i, int64_t& out) {
                if (!x.valid(i)) {
                    return false;
                }
                out = datetime::floorDiv(x[i], 1000);
                return true;
            });
    }
    if (auto e = flag.check()) {
        throw OverflowException("Value " + operandText(args[0], e->row) +
                                " is not within TIMESTAMP range.");
    }
    return result;
}

// TO_YEARS ... TO_MICROSECONDS: INT64 -> INTERVAL
template<int PART>
std::unique_ptr<cudf::column> toInterval(std::vector<Operand>& args, const ExecContext& ec) {
    auto x = kernels::in<int64_t>(args[0]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::makeIntervals(ec.numRows, [=] __device__(cudf::size_type i, IntervalParts& p) {
        if (!x.valid(i)) {
            return false;
        }
        const __int128 v = x[i];
        __int128 months = 0, days = 0, micros = 0;
        switch (PART) {
        case P_YEAR: months = v * 12; break;
        case P_MONTH: months = v; break;
        case P_DAY: days = v; break;
        case P_HOUR: micros = v * 3'600'000'000; break;
        case P_MINUTE: micros = v * 60'000'000; break;
        case P_SECOND: micros = v * 1'000'000; break;
        case P_MILLISECOND: micros = v * 1000; break;
        default: micros = v; break;
        }
        if (months > INT32_MAX || months < INT32_MIN || days > INT32_MAX || days < INT32_MIN ||
            micros > INT64_MAX || micros < INT64_MIN) {
            err.raise(i);
            return false;
        }
        p = IntervalParts{static_cast<int32_t>(months), static_cast<int32_t>(days),
            static_cast<int64_t>(micros)};
        return true;
    });
    if (auto e = flag.check()) {
        throw OverflowException("Value " + operandText(args[0], e->row) +
                                " is not within INTERVAL range.");
    }
    return result;
}

std::unique_ptr<cudf::column> currentTime(std::vector<Operand>&, const ExecContext& ec, bool date) {
    const auto ts = ec.eval.queryTimestamp;
    if (date) {
        return makeConstantColumn(
            Value::fixed(LogicalType(TypeID::DATE), static_cast<int32_t>(datetime::floorDiv(ts, DAY))),
            TypeID::DATE, ec.numRows);
    }
    return makeConstantColumn(Value::fixed(LogicalType(TypeID::TIMESTAMP), ts), TypeID::TIMESTAMP,
        ec.numRows);
}

// ---------------------------------------------------------------------------------------------
// EXP-12 arithmetic

constexpr int ERR_RANGE = 1;

[[noreturn]] void temporalOverflow(std::vector<Operand>& args, const char* op, int64_t row,
    const LogicalType& type) {
    throw OverflowException("Value " + operandText(args[0], row) + " " + op + " " +
                            operandText(args[1], row) + " is not within " + type.toString() +
                            " range.");
}

// DATE +/- INT64 days (SIGN = +1 / -1); SWAP: INT64 + DATE.
template<int SIGN, bool SWAP>
std::unique_ptr<cudf::column> dateAddDays(std::vector<Operand>& args, const ExecContext& ec) {
    auto d = kernels::in<int32_t>(args[SWAP ? 1 : 0]);
    auto n = kernels::in<int64_t>(args[SWAP ? 0 : 1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<int32_t>(toCudfType(TypeID::DATE), ec.numRows,
        [=] __device__(cudf::size_type i, int32_t& out) {
            if (!d.valid(i) || !n.valid(i)) {
                return false;
            }
            const __int128 v = static_cast<__int128>(d[i]) + SIGN * static_cast<__int128>(n[i]);
            if (v > INT32_MAX || v < INT32_MIN) {
                err.raise(i, ERR_RANGE);
                return false;
            }
            out = static_cast<int32_t>(v);
            return true;
        });
    if (auto e = flag.check()) {
        temporalOverflow(args, SIGN > 0 ? "+" : "-", e->row, TypeID::DATE);
    }
    return result;
}

std::unique_ptr<cudf::column> dateDiff(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::in<int32_t>(args[0]);
    auto b = kernels::in<int32_t>(args[1]);
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!a.valid(i) || !b.valid(i)) {
                return false;
            }
            out = static_cast<int64_t>(a[i]) - b[i];
            return true;
        });
}

// DATE / TIMESTAMP +/- INTERVAL. KIND 0 = DATE (micros truncated to whole days), 1 = TIMESTAMP.
__device__ bool addInterval(int kind, int64_t v, IntervalParts p, int sign, int64_t& out) {
    if (kind == 0) {
        const int64_t days = kernels::addMonthsToDays(v, sign * static_cast<int64_t>(p.months));
        const __int128 r = static_cast<__int128>(days) + sign * static_cast<__int128>(p.days) +
                           sign * static_cast<__int128>(p.micros / DAY);
        if (r > INT32_MAX || r < INT32_MIN) {
            return false;
        }
        out = static_cast<int64_t>(r);
        return true;
    }
    const int64_t days = datetime::floorDiv(v, DAY);
    const int64_t tod = v - days * DAY;
    const int64_t newDays = kernels::addMonthsToDays(days, sign * static_cast<int64_t>(p.months));
    const __int128 r = (static_cast<__int128>(newDays) + sign * static_cast<__int128>(p.days)) * DAY +
                       tod + sign * static_cast<__int128>(p.micros);
    if (r > INT64_MAX || r < INT64_MIN) {
        return false;
    }
    out = static_cast<int64_t>(r);
    return true;
}

template<int KIND, int SIGN, bool SWAP>
std::unique_ptr<cudf::column> plusInterval(std::vector<Operand>& args, const ExecContext& ec) {
    using T = std::conditional_t<KIND == 0, int32_t, int64_t>;
    auto x = kernels::in<T>(args[SWAP ? 1 : 0]);
    auto iv = kernels::intervalIn(args[SWAP ? 0 : 1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<T>(toCudfType(ec.resultType()), ec.numRows,
        [=] __device__(cudf::size_type i, T& out) {
            if (!x.valid(i) || !iv.valid(i)) {
                return false;
            }
            int64_t r;
            if (!addInterval(KIND, x[i], iv[i], SIGN, r)) {
                err.raise(i, ERR_RANGE);
                return false;
            }
            out = static_cast<T>(r);
            return true;
        });
    if (auto e = flag.check()) {
        temporalOverflow(args, SIGN > 0 ? "+" : "-", e->row, ec.resultType());
    }
    return result;
}

std::unique_ptr<cudf::column> timestampDiff(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::in<int64_t>(args[0]);
    auto b = kernels::in<int64_t>(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::makeIntervals(ec.numRows, [=] __device__(cudf::size_type i, IntervalParts& p) {
        if (!a.valid(i) || !b.valid(i)) {
            return false;
        }
        const __int128 diff = static_cast<__int128>(a[i]) - b[i];
        const __int128 days = diff / DAY;
        if (days > INT32_MAX || days < INT32_MIN) {
            err.raise(i, ERR_RANGE);
            return false;
        }
        p = IntervalParts{0, static_cast<int32_t>(days), static_cast<int64_t>(diff - days * DAY)};
        return true;
    });
    if (auto e = flag.check()) {
        temporalOverflow(args, "-", e->row, TypeID::INTERVAL);
    }
    return result;
}

template<int SIGN>
std::unique_ptr<cudf::column> intervalAdd(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::intervalIn(args[0]);
    auto b = kernels::intervalIn(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::makeIntervals(ec.numRows, [=] __device__(cudf::size_type i, IntervalParts& p) {
        if (!a.valid(i) || !b.valid(i)) {
            return false;
        }
        const auto x = a[i];
        const auto y = b[i];
        const __int128 m = static_cast<__int128>(x.months) + SIGN * static_cast<__int128>(y.months);
        const __int128 d = static_cast<__int128>(x.days) + SIGN * static_cast<__int128>(y.days);
        const __int128 u = static_cast<__int128>(x.micros) + SIGN * static_cast<__int128>(y.micros);
        if (m > INT32_MAX || m < INT32_MIN || d > INT32_MAX || d < INT32_MIN || u > INT64_MAX ||
            u < INT64_MIN) {
            err.raise(i, ERR_RANGE);
            return false;
        }
        p = IntervalParts{static_cast<int32_t>(m), static_cast<int32_t>(d), static_cast<int64_t>(u)};
        return true;
    });
    if (auto e = flag.check()) {
        temporalOverflow(args, SIGN > 0 ? "+" : "-", e->row, TypeID::INTERVAL);
    }
    return result;
}

// INTERVAL / INT64: remainders cascade (a month = 30 days, a day = 24 hours).
std::unique_ptr<cudf::column> intervalDivide(std::vector<Operand>& args, const ExecContext& ec) {
    auto a = kernels::intervalIn(args[0]);
    auto k = kernels::in<int64_t>(args[1]);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::makeIntervals(ec.numRows, [=] __device__(cudf::size_type i, IntervalParts& p) {
        if (!a.valid(i) || !k.valid(i)) {
            return false;
        }
        const int64_t n = k[i];
        if (n == 0) {
            err.raise(i);
            return false;
        }
        const auto x = a[i];
        const int64_t months = x.months / n;
        const __int128 days = x.days + static_cast<__int128>(x.months % n) * 30;
        const __int128 micros = x.micros + (days % n) * DAY;
        p = IntervalParts{static_cast<int32_t>(months), static_cast<int32_t>(days / n),
            static_cast<int64_t>(micros / n)};
        return true;
    });
    if (flag.check()) {
        throw RuntimeException("Divide by zero.");
    }
    return result;
}

ScalarFunction fixedFn(std::string name, std::vector<TypeID> params, TypeID result,
    ScalarExecFn exec, uint32_t flags = FN_DEFAULT) {
    return makeFunction(std::move(name), std::move(params), result, std::move(exec), flags);
}

} // namespace

void registerDateFunctions(FunctionRegistry& r) {
    const auto S = TypeID::STRING, D = TypeID::DATE, T = TypeID::TIMESTAMP, I = TypeID::INTERVAL,
               N = TypeID::INT64;
    r.addScalar(fixedFn("DATE_PART", {S, D}, N, datePart<0>, FN_MAY_THROW));
    r.addScalar(fixedFn("DATE_PART", {S, T}, N, datePart<1>, FN_MAY_THROW));
    r.addScalar(fixedFn("DATE_PART", {S, I}, N, datePart<2>, FN_MAY_THROW));
    r.addAlias("DATEPART", "DATE_PART");
    r.addScalar(fixedFn("DATE_TRUNC", {S, D}, D, dateTrunc<0>, FN_MAY_THROW));
    r.addScalar(fixedFn("DATE_TRUNC", {S, T}, T, dateTrunc<1>, FN_MAY_THROW));
    r.addAlias("DATETRUNC", "DATE_TRUNC");
    r.addScalar(fixedFn("DAYNAME", {D}, S, nameOf<0, false>));
    r.addScalar(fixedFn("DAYNAME", {T}, S, nameOf<1, false>));
    r.addScalar(fixedFn("MONTHNAME", {D}, S, nameOf<0, true>));
    r.addScalar(fixedFn("MONTHNAME", {T}, S, nameOf<1, true>));
    r.addScalar(fixedFn("LAST_DAY", {D}, D, lastDay<0>));
    r.addScalar(fixedFn("LAST_DAY", {T}, D, lastDay<1>));
    r.addScalar(fixedFn("MAKE_DATE", {N, N, N}, D, makeDate, FN_MAY_THROW));
    for (const char* name : {"GREATEST", "LEAST"}) {
        ScalarFunction fn;
        fn.name = name;
        fn.params = {TypeID::ANY, TypeID::ANY};
        const bool greatest = std::string(name) == "GREATEST";
        fn.bind = [](const std::vector<ExprPtr>& args) {
            auto t = commonType(args[0]->type, args[1]->type);
            return BindResult{{t, t}, t, nullptr};
        };
        fn.exec = [greatest](std::vector<Operand>& args, const ExecContext& ec) {
            auto pickFirst = compareOperands(args[0], args[1], greatest ? CmpOp::GE : CmpOp::LE,
                ec.numRows);
            return cudf::copy_if_else(args[0].materialize(ec.numRows),
                args[1].materialize(ec.numRows), pickFirst->view(), gpu::stream(),
                gpu::memoryResource());
        };
        r.addScalar(std::move(fn));
    }
    r.addScalar(fixedFn("CURRENT_DATE", {}, D,
        [](std::vector<Operand>& a, const ExecContext& ec) { return currentTime(a, ec, true); },
        FN_VOLATILE));
    r.addScalar(fixedFn("CURRENT_TIMESTAMP", {}, T,
        [](std::vector<Operand>& a, const ExecContext& ec) { return currentTime(a, ec, false); },
        FN_VOLATILE));
    r.addScalar(fixedFn("CENTURY", {T}, N, century));
    r.addScalar(fixedFn("EPOCH_MS", {N}, T, epoch<0>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_TIMESTAMP", {TypeID::DOUBLE}, T, epoch<1>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_EPOCH_MS", {T}, N, epoch<2>));
    r.addScalar(fixedFn("TO_YEARS", {N}, I, toInterval<P_YEAR>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_MONTHS", {N}, I, toInterval<P_MONTH>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_DAYS", {N}, I, toInterval<P_DAY>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_HOURS", {N}, I, toInterval<P_HOUR>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_MINUTES", {N}, I, toInterval<P_MINUTE>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_SECONDS", {N}, I, toInterval<P_SECOND>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_MILLISECONDS", {N}, I, toInterval<P_MILLISECOND>, FN_MAY_THROW));
    r.addScalar(fixedFn("TO_MICROSECONDS", {N}, I, toInterval<P_MICROSECOND>, FN_MAY_THROW));

    // EXP-12
    r.addScalar(fixedFn("+", {D, N}, D, dateAddDays<1, false>, FN_MAY_THROW));
    r.addScalar(fixedFn("+", {N, D}, D, dateAddDays<1, true>, FN_MAY_THROW));
    r.addScalar(fixedFn("-", {D, N}, D, dateAddDays<-1, false>, FN_MAY_THROW));
    r.addScalar(fixedFn("-", {D, D}, N, dateDiff));
    r.addScalar(fixedFn("+", {D, I}, D, plusInterval<0, 1, false>, FN_MAY_THROW));
    r.addScalar(fixedFn("+", {I, D}, D, plusInterval<0, 1, true>, FN_MAY_THROW));
    r.addScalar(fixedFn("-", {D, I}, D, plusInterval<0, -1, false>, FN_MAY_THROW));
    r.addScalar(fixedFn("+", {T, I}, T, plusInterval<1, 1, false>, FN_MAY_THROW));
    r.addScalar(fixedFn("+", {I, T}, T, plusInterval<1, 1, true>, FN_MAY_THROW));
    r.addScalar(fixedFn("-", {T, I}, T, plusInterval<1, -1, false>, FN_MAY_THROW));
    r.addScalar(fixedFn("-", {T, T}, I, timestampDiff, FN_MAY_THROW));
    r.addScalar(fixedFn("+", {I, I}, I, intervalAdd<1>, FN_MAY_THROW));
    r.addScalar(fixedFn("-", {I, I}, I, intervalAdd<-1>, FN_MAY_THROW));
    r.addScalar(fixedFn("/", {I, N}, I, intervalDivide, FN_MAY_THROW));
}

} // namespace creekdb
