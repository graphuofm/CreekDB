#include "storage/temporal_timezone.h"
#include "storage/text_parse.h"

#include "extension/json/json_device.cuh"

#include <math_constants.h>

#include <cuda/std/utility>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include "common/cudf_types.h"
#include "common/datetime.h"
#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

namespace {

using cudf::size_type;
using Pair = cuda::std::pair<const char*, size_type>;

constexpr int BLOCK = 256;

int gridFor(int64_t n) {
    return static_cast<int>((n + BLOCK - 1) / BLOCK);
}

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

auto policy() {
    return rmm::exec_policy_nosync(gpu::stream(), mr());
}

// ---------------------------------------------------------------- device scalar parsers

__device__ inline bool isSpace(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

__device__ inline char lowerChar(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

__device__ inline void trim(const char*& p, size_type& n) {
    while (n > 0 && isSpace(*p)) {
        p++;
        n--;
    }
    while (n > 0 && isSpace(p[n - 1])) {
        n--;
    }
}

__device__ inline bool equalsIgnoreCase(const char* p, size_type n, const char* word) {
    size_type i = 0;
    for (; i < n; i++) {
        if (word[i] == 0 || lowerChar(p[i]) != word[i]) {
            return false;
        }
    }
    return word[i] == 0;
}

__device__ inline bool isDigit(char c) {
    return c >= '0' && c <= '9';
}

// Unsigned decimal digits into a 128-bit accumulator, failing above `limit`.
__device__ bool parseDigits(const char*& p, const char* end, unsigned __int128 limit,
    unsigned __int128& out) {
    if (p == end || !isDigit(*p)) {
        return false;
    }
    unsigned __int128 v = 0;
    while (p < end && isDigit(*p)) {
        auto d = static_cast<unsigned>(*p - '0');
        if (d > limit || v > (limit - d) / 10) {
            return false; // v * 10 + d would exceed the limit (or wrap)
        }
        v = v * 10 + d;
        p++;
    }
    out = v;
    return true;
}

__device__ bool parseSigned(const char* p, size_type n, __int128 min, __int128 max, __int128& out) {
    trim(p, n);
    const char* end = p + n;
    bool negative = false;
    if (p < end && (*p == '+' || *p == '-')) {
        negative = *p == '-';
        p++;
    }
    // |min| without overflowing for the most negative 128-bit value.
    unsigned __int128 limit = negative ? static_cast<unsigned __int128>(-(min + 1)) + 1
                                       : static_cast<unsigned __int128>(max);
    unsigned __int128 v;
    if (!parseDigits(p, end, limit, v) || p != end) {
        return false;
    }
    out = negative ? -static_cast<__int128>(v) : static_cast<__int128>(v);
    return true;
}

__device__ const double POW10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

__device__ bool parseDouble(const char* p, size_type n, double& out) {
    trim(p, n);
    if (n == 0) {
        return false;
    }
    const char* end = p + n;
    bool negative = false;
    if (*p == '+' || *p == '-') {
        negative = *p == '-';
        p++;
    }
    auto rest = static_cast<size_type>(end - p);
    if (equalsIgnoreCase(p, rest, "nan")) {
        out = CUDART_NAN;
        return true;
    }
    if (equalsIgnoreCase(p, rest, "inf") || equalsIgnoreCase(p, rest, "infinity")) {
        out = negative ? -CUDART_INF : CUDART_INF;
        return true;
    }
    uint64_t mantissa = 0;
    int digits = 0;
    int exp10 = 0;
    bool any = false;
    while (p < end && isDigit(*p)) {
        any = true;
        if (digits < 19) {
            mantissa = mantissa * 10 + (*p - '0');
            if (mantissa) {
                digits++;
            }
        } else {
            exp10++;
        }
        p++;
    }
    if (p < end && *p == '.') {
        p++;
        while (p < end && isDigit(*p)) {
            any = true;
            if (digits < 19) {
                mantissa = mantissa * 10 + (*p - '0');
                if (mantissa) {
                    digits++;
                }
                exp10--;
            }
            p++;
        }
    }
    if (!any) {
        return false;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        p++;
        bool eneg = false;
        if (p < end && (*p == '+' || *p == '-')) {
            eneg = *p == '-';
            p++;
        }
        if (p == end || !isDigit(*p)) {
            return false;
        }
        int e = 0;
        while (p < end && isDigit(*p)) {
            if (e < 100000) {
                e = e * 10 + (*p - '0');
            }
            p++;
        }
        exp10 += eneg ? -e : e;
    }
    if (p != end) {
        return false;
    }
    double v;
    if (mantissa == 0) {
        v = 0;
    } else if (mantissa <= (uint64_t{1} << 53) && exp10 >= -22 && exp10 <= 22) {
        // Clinger's fast path: both operands exact, so the result is correctly rounded.
        v = static_cast<double>(mantissa);
        v = exp10 < 0 ? v / POW10[-exp10] : v * POW10[exp10];
    } else {
        v = static_cast<double>(mantissa) * pow(10.0, static_cast<double>(exp10));
    }
    out = negative ? -v : v;
    return true;
}

__device__ bool parseDecimal(const char* p, size_type n, int precision, int scale, __int128& out) {
    trim(p, n);
    const char* end = p + n;
    bool negative = false;
    if (p < end && (*p == '+' || *p == '-')) {
        negative = *p == '-';
        p++;
    }
    __int128 v = 0;
    int intDigits = 0, fracDigits = 0;
    bool any = false, roundUp = false;
    while (p < end && isDigit(*p)) {
        any = true;
        v = v * 10 + (*p - '0');
        if (v != 0) {
            intDigits++;
        }
        if (intDigits > precision - scale) {
            return false;
        }
        p++;
    }
    if (p < end && *p == '.') {
        p++;
        while (p < end && isDigit(*p)) {
            any = true;
            if (fracDigits < scale) {
                v = v * 10 + (*p - '0');
                fracDigits++;
            } else if (fracDigits == scale) {
                roundUp = *p >= '5';
                fracDigits++;
            }
            p++;
        }
    }
    if (!any || p != end) {
        return false;
    }
    for (int i = fracDigits; i < scale; i++) {
        v *= 10;
    }
    if (roundUp) {
        v += 1;
    }
    out = negative ? -v : v;
    return true;
}

__device__ bool daysInMonthOk(int64_t y, int m, int d) {
    if (m < 1 || m > 12 || d < 1) {
        return false;
    }
    const int days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    return d <= days[m - 1] + (m == 2 && leap);
}

// Parses a date at p, advancing p.
__device__ bool parseDatePart(const char*& p, const char* end, int64_t& days) {
    bool negative = false;
    if (p < end && *p == '-') {
        negative = true;
        p++;
    }
    unsigned __int128 y, m, d;
    if (!parseDigits(p, end, 999999, y) || p == end || (*p != '-' && *p != '/' && *p != '\\' && *p != ' ')) {
        return false;
    }
    char sep = *p++;
    if (!parseDigits(p, end, 99, m) || p == end || *p != sep) {
        return false;
    }
    p++;
    if (!parseDigits(p, end, 99, d)) {
        return false;
    }
    int64_t year = negative ? -static_cast<int64_t>(y) : static_cast<int64_t>(y);
    if (!daysInMonthOk(year, static_cast<int>(m), static_cast<int>(d))) {
        return false;
    }
    days = datetime::daysFromCivil(year, static_cast<uint32_t>(m), static_cast<uint32_t>(d));
    return true;
}

__device__ bool parseDate(const char* p, size_type n, int32_t& out) {
    trim(p, n);
    const char* end = p + n;
    int64_t days;
    if (!parseDatePart(p, end, days) || p != end) {
        return false;
    }
    if (days < INT32_MIN || days > INT32_MAX) {
        return false;
    }
    out = static_cast<int32_t>(days);
    return true;
}

// hh:mm[:ss[.fffffffff]] at p, advancing p; nanoseconds.
__device__ bool parseTimePartNanos(const char*& p, const char* end, __int128& nanos,
    bool hoursUnbounded) {
    unsigned __int128 h, m, s = 0;
    if (!parseDigits(p, end, hoursUnbounded ? 999999999 : 24, h) || p == end || *p != ':') {
        return false;
    }
    p++;
    if (!parseDigits(p, end, 59, m)) {
        return false;
    }
    int64_t frac = 0;
    if (p < end && *p == ':') {
        p++;
        if (!parseDigits(p, end, 60, s)) {
            return false;
        }
        if (p < end && *p == '.') {
            p++;
            int digits = 0;
            if (p == end || !isDigit(*p)) {
                return false;
            }
            while (p < end && isDigit(*p)) {
                if (digits < 9) {
                    frac = frac * 10 + (*p - '0');
                    digits++;
                }
                p++;
            }
            while (digits < 9) {
                frac *= 10;
                digits++;
            }
        }
    }
    nanos = ((static_cast<__int128>(h) * 60 + static_cast<__int128>(m)) * 60 +
                static_cast<__int128>(s)) *
                1000000000 +
            frac;
    return true;
}

__device__ bool parseTimePart(const char*& p, const char* end, int64_t& micros, bool hoursUnbounded) {
    __int128 nanos;
    if (!parseTimePartNanos(p, end, nanos, hoursUnbounded)) {
        return false;
    }
    micros = static_cast<int64_t>(nanos / 1000);
    return true;
}

__device__ __int128 floorDiv128(__int128 a, __int128 b) {
    auto q = a / b;
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q;
}

// Nanoseconds since the epoch (UTC).
__device__ bool parseTimestampNanos(const char* p, size_type n, __int128& out) {
    trim(p, n);
    const char* end = p + n;
    int64_t days;
    if (!parseDatePart(p, end, days)) {
        return false;
    }
    __int128 nanos = 0;
    if (p < end && (*p == ' ' || *p == 'T' || *p == 't')) {
        while (p < end && (*p == ' ' || *p == 'T' || *p == 't')) {
            p++;
        }
        if (!parseTimePartNanos(p, end, nanos, false)) {
            return false;
        }
    }
    while (p < end && *p == ' ') {
        p++;
    }
    if (p < end && (*p == 'Z' || *p == 'z')) {
        p++;
    }
    if (p < end && (*p == '+' || *p == '-')) {
        bool negative = *p == '-';
        p++;
        unsigned __int128 hh, mm = 0;
        if (!parseDigits(p, end, 9999, hh)) {
            return false;
        }
        if (p < end && *p == ':') {
            p++;
            if (!parseDigits(p, end, 59, mm)) {
                return false;
            }
        } else if (hh >= 100) {
            mm = hh % 100; // +hhmm
            hh /= 100;
        }
        __int128 offset = (static_cast<__int128>(hh) * 60 + static_cast<__int128>(mm)) * 60 *
                          1000000000;
        nanos -= negative ? -offset : offset;
    }
    if (p != end) {
        return false;
    }
    out = static_cast<__int128>(days) * 86400 * 1000000000 + nanos;
    return true;
}

// The timestamp in units of `unitNanos` (1 = ns, 1000 = us, ...), floored; false out of range.
__device__ bool parseTimestampUnit(const char* p, size_type n, int64_t unitNanos, int64_t& out) {
    __int128 nanos;
    if (!parseTimestampNanos(p, n, nanos)) {
        return false;
    }
    auto v = floorDiv128(nanos, unitNanos);
    if (v < INT64_MIN || v > INT64_MAX) {
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

__device__ bool parseTimestamp(const char* p, size_type n, int64_t& out) {
    return parseTimestampUnit(p, n, 1000, out);
}

// Interval unit: 0 years, 1 months, 2 weeks, 3 days, 4 hours, 5 minutes, 6 seconds,
// 7 milliseconds, 8 microseconds, 9 decades, 10 centuries, 11 millennia; -1 unknown.
__device__ int intervalUnit(const char* w, size_type n) {
    struct Name {
        const char* text;
        int unit;
    };
    const Name names[] = {{"year", 0}, {"years", 0}, {"y", 0}, {"yr", 0}, {"yrs", 0},
        {"month", 1}, {"months", 1}, {"mon", 1}, {"mons", 1}, {"week", 2}, {"weeks", 2},
        {"w", 2}, {"day", 3}, {"days", 3}, {"d", 3}, {"hour", 4}, {"hours", 4}, {"h", 4},
        {"hr", 4}, {"hrs", 4}, {"minute", 5}, {"minutes", 5}, {"min", 5}, {"mins", 5},
        {"m", 5}, {"second", 6}, {"seconds", 6}, {"sec", 6}, {"secs", 6}, {"s", 6},
        {"millisecond", 7}, {"milliseconds", 7}, {"ms", 7}, {"msec", 7}, {"msecs", 7},
        {"microsecond", 8}, {"microseconds", 8}, {"us", 8}, {"usec", 8}, {"usecs", 8},
        {"decade", 9}, {"decades", 9}, {"dec", 9}, {"decs", 9}, {"century", 10}, {"centuries", 10},
        {"cent", 10}, {"cents", 10},
        {"millennium", 11}, {"millennia", 11}, {"millenniums", 11}};
    for (auto& name : names) {
        if (equalsIgnoreCase(w, n, name.text)) {
            return name.unit;
        }
    }
    return -1;
}

__device__ bool parseInterval(const char* p, size_type n, int32_t& months, int32_t& days,
    int64_t& micros) {
    trim(p, n);
    const char* end = p + n;
    int64_t mo = 0, d = 0, us = 0;
    bool any = false;
    while (p < end) {
        while (p < end && isSpace(*p)) {
            p++;
        }
        if (p == end) {
            break;
        }
        bool negative = false;
        if (*p == '+' || *p == '-') {
            negative = *p == '-';
            p++;
        }
        const char* numberStart = p;
        unsigned __int128 v;
        if (!parseDigits(p, end, INT64_MAX, v)) {
            return false;
        }
        if (p < end && *p == ':') {
            p = numberStart;
            int64_t t;
            if (!parseTimePart(p, end, t, true)) {
                return false;
            }
            us += negative ? -t : t;
            any = true;
            continue;
        }
        int64_t value = negative ? -static_cast<int64_t>(v) : static_cast<int64_t>(v);
        while (p < end && isSpace(*p)) {
            p++;
        }
        const char* w = p;
        while (p < end && ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z'))) {
            p++;
        }
        switch (intervalUnit(w, static_cast<size_type>(p - w))) {
        case 0: mo += value * 12; break;
        case 1: mo += value; break;
        case 2: d += value * 7; break;
        case 3: d += value; break;
        case 4: us += value * 3600 * datetime::MICROS_PER_SECOND; break;
        case 5: us += value * 60 * datetime::MICROS_PER_SECOND; break;
        case 6: us += value * datetime::MICROS_PER_SECOND; break;
        case 7: us += value * 1000; break;
        case 8: us += value; break;
        case 9: mo += value * 120; break;
        case 10: mo += value * 1200; break;
        case 11: mo += value * 12000; break;
        default: return false;
        }
        any = true;
    }
    if (!any || mo < INT32_MIN || mo > INT32_MAX || d < INT32_MIN || d > INT32_MAX) {
        return false;
    }
    months = static_cast<int32_t>(mo);
    days = static_cast<int32_t>(d);
    micros = us;
    return true;
}

__device__ int hexValue(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    c = lowerChar(c);
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    return -1;
}

// 36 canonical characters into out.
__device__ bool parseUuid(const char* p, size_type n, char* out) {
    trim(p, n);
    if (n >= 2 && p[0] == '{' && p[n - 1] == '}') {
        p++;
        n -= 2;
    }
    int digits = 0;
    char hex[32];
    for (size_type i = 0; i < n; i++) {
        if (p[i] == '-') {
            continue;
        }
        if (hexValue(p[i]) < 0 || digits == 32) {
            return false;
        }
        hex[digits++] = lowerChar(p[i]);
    }
    if (digits != 32) {
        return false;
    }
    int k = 0;
    for (int i = 0; i < 36; i++) {
        out[i] = (i == 8 || i == 13 || i == 18 || i == 23) ? '-' : hex[k++];
    }
    return true;
}

__device__ bool parseBool(const char* p, size_type n, bool& out) {
    trim(p, n);
    if (equalsIgnoreCase(p, n, "true")) {
        out = true;
        return true;
    }
    if (equalsIgnoreCase(p, n, "false")) {
        out = false;
        return true;
    }
    if (n == 1 && (*p == '0' || *p == '1' || *p == 't' || *p == 'T' || *p == 'f' || *p == 'F')) {
        out = *p == '1' || *p == 't' || *p == 'T';
        return true;
    }
    return false;
}

// ---------------------------------------------------------------- column builders

struct Output {
    std::unique_ptr<cudf::column> column;
    rmm::device_uvector<uint8_t> errors;
    int64_t numErrors = -1; // -1: not counted
};

// Null mask from validity bytes plus the null and error counts (and an optional extra device
// value, e.g. a strings total size), all with one readback.
struct Packed {
    rmm::device_buffer mask;
    size_type nulls = 0;
    int64_t errors = 0;
    int64_t extra = 0;
};

__global__ void packKernel(const uint8_t* valid, const uint8_t* errors, size_type n,
    cudf::bitmask_type* mask, unsigned long long* counts, const int64_t* extra) {
    auto w = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (w == 0 && extra) {
        counts[2] = static_cast<unsigned long long>(*extra);
    }
    if (w * 32 >= n) {
        return;
    }
    cudf::bitmask_type word = 0;
    int nulls = 0, errs = 0;
    for (int b = 0; b < 32; b++) {
        auto r = w * 32 + b;
        if (r < n) {
            if (valid[r]) {
                word |= cudf::bitmask_type{1} << b;
            } else {
                nulls++;
            }
            errs += errors[r] != 0;
        }
    }
    mask[w] = word;
    if (nulls) {
        atomicAdd(counts, static_cast<unsigned long long>(nulls));
    }
    if (errs) {
        atomicAdd(counts + 1, static_cast<unsigned long long>(errs));
    }
}

Packed pack(const rmm::device_uvector<uint8_t>& valid, const rmm::device_uvector<uint8_t>& errors,
    const int64_t* extra = nullptr) {
    auto n = static_cast<size_type>(valid.size());
    Packed p;
    p.mask = rmm::device_buffer(cudf::bitmask_allocation_size_bytes(n), gpu::stream(), mr());
    rmm::device_uvector<unsigned long long> counts(3, gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemsetAsync(counts.data(), 0, 3 * sizeof(unsigned long long),
        gpu::stream().get()));
    auto words = (static_cast<int64_t>(n) + 31) / 32;
    if (words > 0 || extra) {
        packKernel<<<gridFor(std::max<int64_t>(words, 1)), BLOCK, 0, gpu::stream().get()>>>(
            valid.data(), errors.data(), n, static_cast<cudf::bitmask_type*>(p.mask.data()),
            counts.data(), extra);
        GG_CUDA_CHECK(cudaGetLastError());
    }
    unsigned long long host[3];
    GG_CUDA_CHECK(cudaMemcpyAsync(host, counts.data(), sizeof(host), cudaMemcpyDeviceToHost,
        gpu::stream().get()));
    gpu::stream().sync();
    p.nulls = static_cast<size_type>(host[0]);
    p.errors = static_cast<int64_t>(host[1]);
    p.extra = static_cast<int64_t>(host[2]);
    if (p.nulls == 0) {
        p.mask = rmm::device_buffer{0, gpu::stream(), mr()};
    }
    return p;
}

std::pair<rmm::device_buffer, size_type> maskFrom(const rmm::device_uvector<uint8_t>& valid) {
    auto n = static_cast<size_type>(valid.size());
    if (n == 0) {
        return {rmm::device_buffer{0, gpu::stream(), mr()}, 0};
    }
    cudf::column_view v(cudf::data_type{cudf::type_id::BOOL8}, n, valid.data(), nullptr, 0);
    auto [mask, nulls] = cudf::bools_to_mask(v, gpu::stream(), mr());
    if (nulls == 0) {
        return {rmm::device_buffer{0, gpu::stream(), mr()}, 0};
    }
    return {std::move(*mask), nulls};
}

// Unquoted "null" (any case) is NULL in nested values.
__device__ bool isNullText(const char* p, size_type n) {
    return p == nullptr || equalsIgnoreCase(p, n, "null");
}

template<typename T, typename F>
__global__ void fixedKernel(const Pair* in, size_type n, T* out, uint8_t* valid, uint8_t* errors,
    F parse) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    auto [p, len] = in[i];
    errors[i] = 0;
    valid[i] = 0;
    out[i] = T{};
    if (p == nullptr) {
        return;
    }
    T v;
    if (parse(p, len, v)) {
        out[i] = v;
        valid[i] = 1;
    } else {
        errors[i] = 1;
    }
}

template<typename T, typename F>
Output fixed(const rmm::device_uvector<Pair>& in, cudf::data_type dtype, F parse) {
    auto n = static_cast<size_type>(in.size());
    rmm::device_uvector<T> values(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> valid(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> errors(n, gpu::stream(), mr());
    if (n > 0) {
        fixedKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, values.data(),
            valid.data(), errors.data(), parse);
        GG_CUDA_CHECK(cudaGetLastError());
    }
    auto p = pack(valid, errors);
    auto col = std::make_unique<cudf::column>(dtype, n, values.release(), std::move(p.mask),
        p.nulls);
    return {std::move(col), std::move(errors), p.errors};
}

// Strings: copies (UUID: canonicalizes, BLOB: decodes \xHH) through a sizes pass and a write pass.
enum class TextKind { STRING, UUID, BLOB, JSON };

__device__ int blobDecode(const char* p, size_type n, char* out) {
    int len = 0;
    for (size_type i = 0; i < n;) {
        if (p[i] == '\\' && i + 3 < n + 0 && (p[i + 1] == 'x' || p[i + 1] == 'X') &&
            hexValue(p[i + 2]) >= 0 && hexValue(p[i + 3]) >= 0) {
            if (out) {
                out[len] = static_cast<char>(hexValue(p[i + 2]) * 16 + hexValue(p[i + 3]));
            }
            len++;
            i += 4;
        } else {
            if (out) {
                out[len] = p[i];
            }
            len++;
            i++;
        }
    }
    return len;
}

__global__ void textSizeKernel(const Pair* in, size_type n, TextKind kind, int32_t* sizes,
    uint8_t* valid, uint8_t* errors) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    auto [p, len] = in[i];
    errors[i] = 0;
    valid[i] = p != nullptr;
    sizes[i] = 0;
    if (!p) {
        return;
    }
    switch (kind) {
    case TextKind::STRING:
        sizes[i] = len;
        break;
    case TextKind::UUID: {
        char tmp[36];
        if (parseUuid(p, len, tmp)) {
            sizes[i] = 36;
        } else {
            valid[i] = 0;
            errors[i] = 1;
        }
        break;
    }
    case TextKind::BLOB:
        sizes[i] = blobDecode(p, len, nullptr);
        break;
    case TextKind::JSON: {
        const char* vb;
        const char* ve;
        if (json::parseDocument(p, p + len, vb, ve)) {
            sizes[i] = len;
        } else {
            valid[i] = 0;
            errors[i] = 1;
        }
        break;
    }
    }
}

__global__ void textWriteKernel(const Pair* in, size_type n, TextKind kind, const int64_t* offsets,
    const uint8_t* valid, char* chars) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || !valid[i]) {
        return;
    }
    auto [p, len] = in[i];
    auto out = chars + offsets[i];
    switch (kind) {
    case TextKind::JSON:
    case TextKind::STRING:
        for (size_type k = 0; k < len; k++) {
            out[k] = p[k];
        }
        break;
    case TextKind::UUID:
        parseUuid(p, len, out);
        break;
    case TextKind::BLOB:
        blobDecode(p, len, out);
        break;
    }
}

Output text(const rmm::device_uvector<Pair>& in, TextKind kind) {
    auto n = static_cast<size_type>(in.size());
    rmm::device_uvector<int32_t> sizes(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> valid(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> errors(n, gpu::stream(), mr());
    if (n > 0) {
        textSizeKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, kind,
            sizes.data(), valid.data(), errors.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    rmm::device_uvector<int64_t> offsets(n + 1, gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemsetAsync(offsets.data(), 0, sizeof(int64_t), gpu::stream().get()));
    thrust::inclusive_scan(policy(), sizes.begin(), sizes.end(), offsets.begin() + 1,
        cuda::std::plus<int64_t>{});
    // One readback: null count, error count and total size.
    auto p = pack(valid, errors, offsets.data() + n);
    auto total = p.extra;
    auto mask = std::move(p.mask);
    auto nulls = p.nulls;
    rmm::device_buffer chars(static_cast<size_t>(total), gpu::stream(), mr());
    if (n > 0) {
        textWriteKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, kind,
            offsets.data(), valid.data(), static_cast<char*>(chars.data()));
        GG_CUDA_CHECK(cudaGetLastError());
    }
    std::unique_ptr<cudf::column> offsetsCol;
    if (total < INT32_MAX) {
        rmm::device_uvector<int32_t> off32(n + 1, gpu::stream(), mr());
        thrust::transform(policy(), offsets.begin(), offsets.end(), off32.begin(),
            [] __device__(int64_t v) { return static_cast<int32_t>(v); });
        offsetsCol = std::make_unique<cudf::column>(std::move(off32), rmm::device_buffer{}, 0);
    } else {
        offsetsCol = std::make_unique<cudf::column>(std::move(offsets), rmm::device_buffer{}, 0);
    }
    auto col = cudf::make_strings_column(n, std::move(offsetsCol), std::move(chars), nulls,
        std::move(mask));
    return {std::move(col), std::move(errors), p.errors};
}

// ---------------------------------------------------------------- nested splitting

__device__ bool hasChar(const char* p, const char* end, char c) {
    for (; p < end; p++) {
        if (*p == c) {
            return true;
        }
    }
    return false;
}

// Scans [p, end) at nesting depth 0 for separator `sep`, skipping brackets and quotes.
// Returns the position of the separator or end.
// In lists a quote opens only where a value starts (ca's is a plain string): at the start, or after a
// bracket, a separator or spaces following one. In the fields of a struct it opens anywhere
// ({str: no space ' , , count'} has one field), as in the reference. At the top of a list a quote that
// nothing closes is a plain character.
__device__ const char* findTopLevel(const char* p, const char* end, char sep, bool quoteAnywhere = false) {
    int depth = 0;
    char quote = 0;
    bool valueStart = true;
    for (; p < end; p++) {
        char c = *p;
        if (quote) {
            if (c == '\\' && p + 1 < end) {
                p++;
            } else if (c == quote) {
                quote = 0;
            }
            continue;
        }
        if ((c == '\'' || c == '"') && (valueStart || quoteAnywhere)) {
            if (quoteAnywhere || depth != 0 || hasChar(p + 1, end, c)) {
                quote = c;
            }
        } else if (c == '[' || c == '{' || c == '(') {
            depth++;
        } else if (c == ']' || c == '}' || c == ')') {
            depth--;
        } else if (c == sep && depth == 0) {
            return p;
        }
        if (c != ' ') {
            valueStart = c == '[' || c == '{' || c == '(' || c == ',' || c == '=' || c == ':';
        }
    }
    return end;
}

// Brackets and quotes all closed in [p, end). At the top of a list a quote that nothing closes is a plain
// character, as in the reference.
__device__ bool balanced(const char* p, const char* end, bool quoteAnywhere) {
    int depth = 0;
    char quote = 0;
    bool valueStart = true;
    for (; p < end; p++) {
        char c = *p;
        if (quote) {
            if (c == '\\' && p + 1 < end) {
                p++;
            } else if (c == quote) {
                quote = 0;
            }
            continue;
        }
        if ((c == '\'' || c == '"') && (valueStart || quoteAnywhere)) {
            if (quoteAnywhere || depth != 0 || hasChar(p + 1, end, c)) {
                quote = c;
            }
        } else if (c == '[' || c == '{' || c == '(') {
            depth++;
        } else if ((c == ']' || c == '}' || c == ')') && --depth < 0) {
            return false;
        }
        if (c != ' ') {
            valueStart = c == '[' || c == '{' || c == '(' || c == ',' || c == '=' || c == ':';
        }
    }
    return depth == 0 && quote == 0;
}

// An element span: trimmed, NULL for empty / null text. Quotes protect separators but stay part
// of the value (as in Kuzu: the list element 'toronto' is the 9-character string 'toronto').
__device__ Pair elementSpan(const char* p, const char* end) {
    auto n = static_cast<size_type>(end - p);
    trim(p, n);
    if (n == 0 || isNullText(p, n)) {
        return {nullptr, 0};
    }
    return {p, n};
}

// A struct field name: trimmed, outer quotes stripped.
__device__ Pair keySpan(const char* p, const char* end) {
    auto n = static_cast<size_type>(end - p);
    trim(p, n);
    if (n >= 2 && (p[0] == '\'' || p[0] == '"') && p[n - 1] == p[0]) {
        return {p + 1, n - 2};
    }
    return n == 0 ? Pair{nullptr, 0} : Pair{p, n};
}

// The inside of a bracketed value, or false when the brackets are missing.
__device__ bool inner(Pair in, char open, char close, const char*& b, const char*& e) {
    auto [p, n] = in;
    trim(p, n);
    if (n < 2 || p[0] != open || p[n - 1] != close) {
        return false;
    }
    b = p + 1;
    e = p + n - 1;
    auto len = static_cast<size_type>(e - b);
    trim(b, len);
    e = b + len;
    return true;
}

// Pass 1 of LIST / MAP: element count per row (0 for NULL / invalid rows).
__global__ void countElements(const Pair* in, size_type n, char open, char close, int32_t* counts,
    uint8_t* valid, uint8_t* errors) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    counts[i] = 0;
    errors[i] = 0;
    valid[i] = 0;
    if (in[i].first == nullptr) {
        return;
    }
    const char *b, *e;
    if (!inner(in[i], open, close, b, e) || !balanced(b, e, open == '{')) {
        errors[i] = 1;
        return;
    }
    valid[i] = 1;
    if (b == e) {
        return;
    }
    int32_t count = 0;
    for (const char* p = b;; ) {
        auto sep = findTopLevel(p, e, ',', open == '{');
        count++;
        if (sep == e) {
            break;
        }
        p = sep + 1;
    }
    counts[i] = count;
}

// Pass 2: element spans (MAP: key and value spans split at the first top-level '=').
__global__ void writeElements(const Pair* in, size_type n, char open, char close,
    const int32_t* offsets, const uint8_t* valid, Pair* elements, Pair* values,
    uint8_t* errors) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || !valid[i]) {
        return;
    }
    const char *b, *e;
    inner(in[i], open, close, b, e);
    if (b == e) {
        return;
    }
    auto k = offsets[i];
    for (const char* p = b;; ) {
        auto sep = findTopLevel(p, e, ',', open == '{');
        if (values) {
            auto eq = findTopLevel(p, sep, '=', true);
            if (eq == sep) {
                errors[i] = 1;
                elements[k] = {nullptr, 0};
                values[k] = {nullptr, 0};
            } else {
                elements[k] = elementSpan(p, eq);
                values[k] = elementSpan(eq + 1, sep);
                if (elements[k].first == nullptr) {
                    errors[i] = 1; // a map does not allow NULL as a key
                }
            }
        } else {
            elements[k] = elementSpan(p, sep);
        }
        k++;
        if (sep == e) {
            break;
        }
        p = sep + 1;
    }
}

// STRUCT: value span of each field per row (fields x rows), matched by name.
__global__ void splitStruct(const Pair* in, size_type n, const char* names,
    const int32_t* nameOffsets, int numFields, Pair* fields, uint8_t* valid, uint8_t* errors) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    errors[i] = 0;
    valid[i] = 0;
    for (int f = 0; f < numFields; f++) {
        fields[static_cast<int64_t>(f) * n + i] = {nullptr, 0};
    }
    if (in[i].first == nullptr) {
        return;
    }
    const char *b, *e;
    if (!inner(in[i], '{', '}', b, e)) {
        errors[i] = 1;
        return;
    }
    valid[i] = 1;
    if (b == e) {
        return;
    }
    for (const char* p = b;; ) {
        auto sep = findTopLevel(p, e, ',', true);
        auto colon = findTopLevel(p, sep, ':', true);
        if (colon == sep) {
            errors[i] = 1;
            valid[i] = 0;
            return;
        }
        auto key = keySpan(p, colon);
        int match = -1;
        for (int f = 0; f < numFields && key.first; f++) {
            auto fn = names + nameOffsets[f];
            auto flen = nameOffsets[f + 1] - nameOffsets[f];
            if (flen == key.second) {
                bool same = true;
                for (int c = 0; c < flen && same; c++) {
                    same = lowerChar(fn[c]) == lowerChar(key.first[c]);
                }
                if (same) {
                    match = f;
                    break;
                }
            }
        }
        if (match < 0) {
            errors[i] = 1;
            valid[i] = 0;
            return;
        }
        fields[static_cast<int64_t>(match) * n + i] = elementSpan(colon + 1, sep);
        if (sep == e) {
            break;
        }
        p = sep + 1;
    }
}

// errors[row] |= any child error in [offsets[row], offsets[row + 1]).
__global__ void propagateErrors(size_type n, const int32_t* offsets, const uint8_t* childErrors,
    uint8_t* errors, uint8_t* valid) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    for (auto k = offsets[i]; k < offsets[i + 1]; k++) {
        if (childErrors[k]) {
            errors[i] = 1;
            valid[i] = 0;
            return;
        }
    }
}

__global__ void arraySizeCheck(size_type n, const int32_t* counts, int32_t size, uint8_t* errors,
    uint8_t* valid) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n && valid[i] && counts[i] != size) {
        errors[i] = 1;
        valid[i] = 0;
    }
}

Output parse(const rmm::device_uvector<Pair>& in, const LogicalType& type);

std::unique_ptr<cudf::column> offsetsColumn(rmm::device_uvector<int32_t>&& offsets) {
    return std::make_unique<cudf::column>(std::move(offsets), rmm::device_buffer{}, 0);
}

// Struct from field outputs; row validity / errors from the struct level and the fields.
Output makeStruct(size_type n, std::vector<Output> fields, rmm::device_uvector<uint8_t>& valid,
    rmm::device_uvector<uint8_t>& errors) {
    std::vector<std::unique_ptr<cudf::column>> children;
    for (auto& f : fields) {
        auto fe = f.errors.data();
        auto e = errors.data();
        auto v = valid.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<size_type>(0), n,
            [fe, e, v] __device__(size_type i) {
                if (fe[i]) {
                    e[i] = 1;
                    v[i] = 0;
                }
            });
        children.push_back(std::move(f.column));
    }
    auto [mask, nulls] = maskFrom(valid);
    auto col = cudf::make_structs_column(n, std::move(children), nulls, std::move(mask),
        gpu::stream(), mr());
    return {std::move(col), std::move(errors)};
}

Output parseList(const rmm::device_uvector<Pair>& in, const LogicalType& type, bool isMap) {
    auto n = static_cast<size_type>(in.size());
    rmm::device_uvector<int32_t> counts(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> valid(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> errors(n, gpu::stream(), mr());
    char open = isMap ? '{' : '[', close = isMap ? '}' : ']';
    if (n > 0) {
        countElements<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, open, close,
            counts.data(), valid.data(), errors.data());
        GG_CUDA_CHECK(cudaGetLastError());
        if (type.id() == TypeID::ARRAY) {
            arraySizeCheck<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n, counts.data(),
                static_cast<int32_t>(type.arraySize()), errors.data(), valid.data());
        }
    }
    // Invalid rows contribute no elements.
    auto c = counts.data();
    auto v = valid.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<size_type>(0), n,
        [c, v] __device__(size_type i) {
            if (!v[i]) {
                c[i] = 0;
            }
        });
    // M-20: the element total in 64 bits before the INT32 offsets are built from it.
    if (thrust::reduce(policy(), counts.begin(), counts.end(), int64_t{0}, thrust::plus<int64_t>()) >
        std::numeric_limits<int32_t>::max()) {
        throw RuntimeException("The lists of one column hold more than 2^31-1 elements in one block.");
    }
    rmm::device_uvector<int32_t> offsets(n + 1, gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemsetAsync(offsets.data(), 0, sizeof(int32_t), gpu::stream().get()));
    thrust::inclusive_scan(policy(), counts.begin(), counts.end(), offsets.begin() + 1);
    int32_t total = 0;
    GG_CUDA_CHECK(cudaMemcpyAsync(&total, offsets.data() + n, sizeof(int32_t),
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    rmm::device_uvector<Pair> elements(total, gpu::stream(), mr());
    rmm::device_uvector<Pair> values(isMap ? total : 0, gpu::stream(), mr());
    if (n > 0) {
        writeElements<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, open, close,
            offsets.data(), valid.data(), elements.data(), isMap ? values.data() : nullptr,
            errors.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    std::unique_ptr<cudf::column> child;
    if (isMap) {
        auto& entry = type.childType();
        auto keys = parse(elements, *entry.fields()[0].type);
        auto vals = parse(values, *entry.fields()[1].type);
        rmm::device_uvector<uint8_t> entryValid(total, gpu::stream(), mr());
        rmm::device_uvector<uint8_t> entryErrors(total, gpu::stream(), mr());
        thrust::fill(policy(), entryValid.begin(), entryValid.end(), uint8_t{1});
        thrust::fill(policy(), entryErrors.begin(), entryErrors.end(), uint8_t{0});
        std::vector<Output> fields;
        fields.push_back(std::move(keys));
        fields.push_back(std::move(vals));
        auto entries = makeStruct(total, std::move(fields), entryValid, entryErrors);
        if (n > 0) {
            propagateErrors<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n, offsets.data(),
                entries.errors.data(), errors.data(), valid.data());
        }
        child = std::move(entries.column);
    } else {
        auto elems = parse(elements, type.childType());
        if (n > 0) {
            propagateErrors<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n, offsets.data(),
                elems.errors.data(), errors.data(), valid.data());
        }
        child = std::move(elems.column);
    }
    auto [mask, nulls] = maskFrom(valid);
    auto col = cudf::make_lists_column(n, offsetsColumn(std::move(offsets)), std::move(child), nulls,
        std::move(mask));
    if (nulls > 0) {
        col = cudf::purge_nonempty_nulls(col->view(), gpu::stream(), mr());
    }
    if (isMap && n > 0) {
        // A map may not repeat a key (as in the reference): compare each row's key count with
        // its distinct key count.
        cudf::lists_column_view lv(col->view());
        auto entries = lv.child();
        cudf::column_view keys(cudf::data_type{cudf::type_id::LIST}, col->size(), nullptr,
            col->view().null_mask(), col->null_count(), 0, {lv.offsets(), entries.child(0)});
        auto distinct = cudf::lists::distinct(cudf::lists_column_view(keys),
            cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL,
            cudf::duplicate_keep_option::KEEP_ANY, gpu::stream(), mr());
        auto all = cudf::lists::count_elements(cudf::lists_column_view(keys), gpu::stream(), mr());
        auto unique = cudf::lists::count_elements(cudf::lists_column_view(distinct->view()),
            gpu::stream(), mr());
        auto a = all->view().data<int32_t>();
        auto u = unique->view().data<int32_t>();
        auto e = errors.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<size_type>(0), n,
            [=] __device__(size_type i) {
                if (a[i] != u[i]) {
                    e[i] = 1;
                }
            });
    }
    return {std::move(col), std::move(errors)};
}

Output parseStruct(const rmm::device_uvector<Pair>& in, const LogicalType& type) {
    auto n = static_cast<size_type>(in.size());
    auto& fieldDefs = type.fields();
    int numFields = static_cast<int>(fieldDefs.size());
    std::string names;
    std::vector<int32_t> nameOffsets{0};
    for (auto& f : fieldDefs) {
        names += f.name;
        nameOffsets.push_back(static_cast<int32_t>(names.size()));
    }
    rmm::device_uvector<char> dNames(names.size(), gpu::stream(), mr());
    rmm::device_uvector<int32_t> dOffsets(nameOffsets.size(), gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemcpyAsync(dNames.data(), names.data(), names.size(), cudaMemcpyHostToDevice,
        gpu::stream().get()));
    GG_CUDA_CHECK(cudaMemcpyAsync(dOffsets.data(), nameOffsets.data(), nameOffsets.size() * 4,
        cudaMemcpyHostToDevice, gpu::stream().get()));
    rmm::device_uvector<Pair> spans(static_cast<size_t>(n) * numFields, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> valid(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> errors(n, gpu::stream(), mr());
    if (n > 0) {
        splitStruct<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, dNames.data(),
            dOffsets.data(), numFields, spans.data(), valid.data(), errors.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    std::vector<Output> fields;
    for (int f = 0; f < numFields; f++) {
        rmm::device_uvector<Pair> fieldSpans(n, gpu::stream(), mr());
        if (n > 0) {
            GG_CUDA_CHECK(cudaMemcpyAsync(fieldSpans.data(), spans.data() + static_cast<int64_t>(f) * n,
                n * sizeof(Pair), cudaMemcpyDeviceToDevice, gpu::stream().get()));
        }
        fields.push_back(parse(fieldSpans, *fieldDefs[f].type));
    }
    return makeStruct(n, std::move(fields), valid, errors);
}

__global__ void intervalKernel(const Pair* in, size_type n, int32_t* months, int32_t* days,
    int64_t* micros, uint8_t* valid, uint8_t* errors) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    months[i] = days[i] = 0;
    micros[i] = 0;
    errors[i] = 0;
    valid[i] = 0;
    auto [p, len] = in[i];
    if (!p) {
        return;
    }
    if (parseInterval(p, len, months[i], days[i], micros[i])) {
        valid[i] = 1;
    } else {
        errors[i] = 1;
    }
}

Output parseIntervalColumn(const rmm::device_uvector<Pair>& in) {
    auto n = static_cast<size_type>(in.size());
    rmm::device_uvector<int32_t> months(n, gpu::stream(), mr()), days(n, gpu::stream(), mr());
    rmm::device_uvector<int64_t> micros(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> valid(n, gpu::stream(), mr()), errors(n, gpu::stream(), mr());
    if (n > 0) {
        intervalKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, months.data(),
            days.data(), micros.data(), valid.data(), errors.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n,
        months.release(), rmm::device_buffer{}, 0));
    children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n,
        days.release(), rmm::device_buffer{}, 0));
    children.push_back(std::make_unique<cudf::column>(
        cudf::data_type{cudf::type_id::DURATION_MICROSECONDS}, n, micros.release(),
        rmm::device_buffer{}, 0));
    auto [mask, nulls] = maskFrom(valid);
    auto col = cudf::make_structs_column(n, std::move(children), nulls, std::move(mask),
        gpu::stream(), mr());
    return {std::move(col), std::move(errors)};
}

template<typename T>
struct IntParser {
    __int128 lo, hi;
    __device__ bool operator()(const char* p, size_type n, T& out) const {
        __int128 v;
        if (!parseSigned(p, n, lo, hi, v)) {
            return false;
        }
        out = static_cast<T>(v);
        return true;
    }
};

template<typename T>
Output parseInt(const rmm::device_uvector<Pair>& in, cudf::type_id id) {
    IntParser<T> parser{static_cast<__int128>(std::numeric_limits<T>::min()),
        static_cast<__int128>(std::numeric_limits<T>::max())};
    return fixed<T>(in, cudf::data_type{id}, parser);
}

struct DoubleParser {
    __device__ bool operator()(const char* p, size_type n, double& out) const {
        return parseDouble(p, n, out);
    }
};
struct FloatParser {
    __device__ bool operator()(const char* p, size_type n, float& out) const {
        double d;
        if (!parseDouble(p, n, d)) {
            return false;
        }
        out = static_cast<float>(d);
        return true;
    }
};
struct BoolParser {
    __device__ bool operator()(const char* p, size_type n, bool& out) const {
        return parseBool(p, n, out);
    }
};
struct DateParser {
    __device__ bool operator()(const char* p, size_type n, int32_t& out) const {
        return parseDate(p, n, out);
    }
};
struct TimestampParser {
    __device__ bool operator()(const char* p, size_type n, int64_t& out) const {
        return parseTimestamp(p, n, out);
    }
};
struct TimestampUnitParser {
    int64_t unitNanos;
    __device__ bool operator()(const char* p, size_type n, int64_t& out) const {
        return parseTimestampUnit(p, n, unitNanos, out);
    }
};
struct Int128Parser {
    __device__ bool operator()(const char* p, size_type n, __int128& out) const {
        const __int128 max = static_cast<__int128>(~static_cast<unsigned __int128>(0) >> 1);
        return parseSigned(p, n, -max - 1, max, out);
    }
};
struct UInt128Parser {
    __device__ bool operator()(const char* p, size_type n, unsigned __int128& out) const {
        trim(p, n);
        const char* end = p + n;
        if (p < end && *p == '+') {
            p++;
        }
        return parseDigits(p, end, ~static_cast<unsigned __int128>(0), out) && p == end;
    }
};

// UINT128 as STRUCT(hi UINT64, lo UINT64).
Output parseUInt128(const rmm::device_uvector<Pair>& in) {
    auto n = static_cast<size_type>(in.size());
    rmm::device_uvector<unsigned __int128> values(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> valid(n, gpu::stream(), mr());
    rmm::device_uvector<uint8_t> errors(n, gpu::stream(), mr());
    if (n > 0) {
        fixedKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(in.data(), n, values.data(),
            valid.data(), errors.data(), UInt128Parser{});
        GG_CUDA_CHECK(cudaGetLastError());
    }
    rmm::device_uvector<uint64_t> hi(n, gpu::stream(), mr()), lo(n, gpu::stream(), mr());
    auto v = values.data();
    auto h = hi.data();
    auto l = lo.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<size_type>(0), n,
        [=] __device__(size_type i) {
            h[i] = static_cast<uint64_t>(v[i] >> 64);
            l[i] = static_cast<uint64_t>(v[i]);
        });
    auto p = pack(valid, errors);
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::UINT64}, n,
        hi.release(), rmm::device_buffer{}, 0));
    children.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::UINT64}, n,
        lo.release(), rmm::device_buffer{}, 0));
    auto col = cudf::make_structs_column(n, std::move(children), p.nulls, std::move(p.mask),
        gpu::stream(), mr());
    return {std::move(col), std::move(errors), p.errors};
}

Output parse(const rmm::device_uvector<Pair>& in, const LogicalType& type);

// UNION: the first member whose type parses the text (in member order) is the active one.
__global__ void unionTagKernel(size_type n, const Pair* in, const uint8_t* const* memberErrors,
    int numMembers, uint8_t* tag, uint8_t* valid, uint8_t* errors) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    tag[i] = 0;
    valid[i] = 0;
    errors[i] = 0;
    if (in[i].first == nullptr) {
        return;
    }
    for (int k = 0; k < numMembers; k++) {
        if (!memberErrors[k][i]) {
            tag[i] = static_cast<uint8_t>(k);
            valid[i] = 1;
            return;
        }
    }
    errors[i] = 1;
}

Output parseUnion(const rmm::device_uvector<Pair>& in, const LogicalType& type) {
    auto n = static_cast<size_type>(in.size());
    auto& members = type.fields();
    std::vector<Output> parsed;
    std::vector<const uint8_t*> errPtrs;
    for (auto& m : members) {
        parsed.push_back(parse(in, *m.type));
        errPtrs.push_back(parsed.back().errors.data());
    }
    rmm::device_uvector<const uint8_t*> dErr(errPtrs.size(), gpu::stream(), mr());
    GG_CUDA_CHECK(cudaMemcpyAsync(dErr.data(), errPtrs.data(), errPtrs.size() * sizeof(void*),
        cudaMemcpyHostToDevice, gpu::stream().get()));
    rmm::device_uvector<uint8_t> tag(n, gpu::stream(), mr()), valid(n, gpu::stream(), mr()),
        errors(n, gpu::stream(), mr());
    if (n > 0) {
        unionTagKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(n, in.data(), dErr.data(),
            static_cast<int>(members.size()), tag.data(), valid.data(), errors.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    // Each member column keeps only the rows where it is the active member.
    for (size_t k = 0; k < members.size(); k++) {
        rmm::device_uvector<uint8_t> keep(n, gpu::stream(), mr());
        rmm::device_uvector<uint8_t> none(n, gpu::stream(), mr());
        auto t = tag.data();
        auto v = valid.data();
        auto kp = keep.data();
        auto mk = static_cast<uint8_t>(k);
        thrust::for_each_n(policy(), thrust::counting_iterator<size_type>(0), n,
            [=] __device__(size_type i) { kp[i] = v[i] && t[i] == mk; });
        thrust::fill(policy(), none.begin(), none.end(), uint8_t{0});
        auto p = pack(keep, none);
        auto& col = parsed[k].column;
        if (p.nulls > 0) {
            // keep AND the member's own validity
            std::vector<cudf::bitmask_type const*> masks{
                static_cast<const cudf::bitmask_type*>(p.mask.data())};
            std::vector<cudf::size_type> begins{0};
            if (col->nullable()) {
                masks.push_back(col->view().null_mask());
                begins.push_back(0);
            }
            auto [m, nulls] = cudf::bitmask_and(masks, begins, n, gpu::stream(), mr());
            col->set_null_mask(std::move(m), nulls);
            if (col->type().id() == cudf::type_id::LIST || col->type().id() == cudf::type_id::STRING ||
                col->type().id() == cudf::type_id::STRUCT) {
                col = cudf::purge_nonempty_nulls(col->view(), gpu::stream(), mr());
            }
        }
        children.push_back(std::move(col));
    }
    auto p = pack(valid, errors);
    children.insert(children.begin(), std::make_unique<cudf::column>(
                                          cudf::data_type{cudf::type_id::UINT8}, n, tag.release(),
                                          rmm::device_buffer{}, 0));
    auto col = cudf::make_structs_column(n, std::move(children), p.nulls, std::move(p.mask),
        gpu::stream(), mr());
    return {std::move(col), std::move(errors), p.errors};
}
template<typename T>
struct DecimalParser {
    int precision, scale;
    __device__ bool operator()(const char* p, size_type n, T& out) const {
        __int128 v;
        if (!parseDecimal(p, n, precision, scale, v)) {
            return false;
        }
        out = static_cast<T>(v);
        return true;
    }
};

Output parse(const rmm::device_uvector<Pair>& in, const LogicalType& type) {
    using cudf::type_id;
    switch (type.id()) {
    case TypeID::BOOL: return fixed<bool>(in, cudf::data_type{type_id::BOOL8}, BoolParser{});
    case TypeID::INT8: return parseInt<int8_t>(in, type_id::INT8);
    case TypeID::INT16: return parseInt<int16_t>(in, type_id::INT16);
    case TypeID::INT32: return parseInt<int32_t>(in, type_id::INT32);
    case TypeID::INT64: return parseInt<int64_t>(in, type_id::INT64);
    case TypeID::UINT8: return parseInt<uint8_t>(in, type_id::UINT8);
    case TypeID::UINT16: return parseInt<uint16_t>(in, type_id::UINT16);
    case TypeID::UINT32: return parseInt<uint32_t>(in, type_id::UINT32);
    case TypeID::UINT64: return parseInt<uint64_t>(in, type_id::UINT64);
    case TypeID::FLOAT: return fixed<float>(in, cudf::data_type{type_id::FLOAT32}, FloatParser{});
    case TypeID::DOUBLE: return fixed<double>(in, cudf::data_type{type_id::FLOAT64}, DoubleParser{});
    case TypeID::DECIMAL: {
        auto dtype = toCudfType(type);
        int p = type.precision(), s = type.scale();
        if (dtype.id() == type_id::DECIMAL32) {
            return fixed<int32_t>(in, dtype, DecimalParser<int32_t>{p, s});
        }
        if (dtype.id() == type_id::DECIMAL64) {
            return fixed<int64_t>(in, dtype, DecimalParser<int64_t>{p, s});
        }
        return fixed<__int128>(in, dtype, DecimalParser<__int128>{p, s});
    }
    case TypeID::DATE:
        return fixed<int32_t>(in, cudf::data_type{type_id::TIMESTAMP_DAYS}, DateParser{});
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_TZ:
        return fixed<int64_t>(in, cudf::data_type{type_id::TIMESTAMP_MICROSECONDS},
            TimestampParser{});
    case TypeID::TIMESTAMP_SEC:
        return fixed<int64_t>(in, cudf::data_type{type_id::TIMESTAMP_SECONDS},
            TimestampUnitParser{1000000000});
    case TypeID::TIMESTAMP_MS:
        return fixed<int64_t>(in, cudf::data_type{type_id::TIMESTAMP_MILLISECONDS},
            TimestampUnitParser{1000000});
    case TypeID::TIMESTAMP_NS:
        return fixed<int64_t>(in, cudf::data_type{type_id::TIMESTAMP_NANOSECONDS},
            TimestampUnitParser{1});
    case TypeID::INT128:
        return fixed<__int128>(in, cudf::data_type{type_id::DECIMAL128, 0}, Int128Parser{});
    case TypeID::UINT128: return parseUInt128(in);
    case TypeID::UNION: return parseUnion(in, type);
    case TypeID::INTERVAL: return parseIntervalColumn(in);
    case TypeID::STRING: return text(in, TextKind::STRING);
    case TypeID::UUID: return text(in, TextKind::UUID);
    case TypeID::BLOB: return text(in, TextKind::BLOB);
    case TypeID::JSON: return text(in, TextKind::JSON);
    case TypeID::LIST:
    case TypeID::ARRAY: return parseList(in, type, false);
    case TypeID::MAP: return parseList(in, type, true);
    case TypeID::STRUCT: return parseStruct(in, type);
    default:
        throw ConversionException("Cannot parse values of type " + type.toString() + " from text.");
    }
}

__global__ void pairsKernel(const char* chars, const int32_t* off32, const int64_t* off64,
    int64_t base, const cudf::bitmask_type* mask, size_type offset, size_type n, Pair* out) {
    auto i = static_cast<size_type>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    auto row = i + offset;
    if (mask && !cudf::bit_is_set(mask, row)) {
        out[i] = {nullptr, 0};
        return;
    }
    int64_t b = off32 ? off32[row] : off64[row];
    int64_t e = off32 ? off32[row + 1] : off64[row + 1];
    out[i] = {chars + (b - base), static_cast<size_type>(e - b)};
}

} // namespace

bool canParse(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::ANY:
    case TypeID::PERIOD:
    case TypeID::INTERNAL_ID:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH:
        return false;
    case TypeID::LIST:
    case TypeID::ARRAY:
        return canParse(type.childType());
    case TypeID::MAP:
        return canParse(*type.childType().fields()[0].type) &&
               canParse(*type.childType().fields()[1].type);
    case TypeID::STRUCT:
    case TypeID::UNION:
        for (auto& f : type.fields()) {
            if (!canParse(*f.type)) {
                return false;
            }
        }
        return true;
    default:
        return true;
    }
}

ParseResult parseText(const cudf::strings_column_view& text, const LogicalType& type) {
    auto n = text.size();
    rmm::device_uvector<Pair> pairs(n, gpu::stream(), mr());
    if (n > 0) {
        auto offsets = text.offsets();
        const char* chars = text.chars_begin(gpu::stream());
        // chars_begin is the start of the whole buffer; offsets are absolute.
        auto is32 = offsets.type().id() == cudf::type_id::INT32;
        pairsKernel<<<gridFor(n), BLOCK, 0, gpu::stream().get()>>>(chars,
            is32 ? offsets.data<int32_t>() : nullptr, is32 ? nullptr : offsets.data<int64_t>(), 0,
            text.parent().null_mask(), text.offset(), n, pairs.data());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    auto out = parse(pairs, type);
    ParseResult result;
    result.numErrors = out.numErrors >= 0
                           ? static_cast<size_type>(out.numErrors)
                           : static_cast<size_type>(thrust::count(policy(), out.errors.begin(),
                                 out.errors.end(), uint8_t{1}));
    result.column = std::move(out.column);
    // tstorage hook (TD-10): text without an offset is in the session time zone.
    switch (type.id()) {
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_TZ:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
        result.column = applySessionZone(std::move(result.column), text.parent());
        break;
    default: break;
    }
    result.errors = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, n,
        out.errors.release(), rmm::device_buffer{}, 0);
    return result;
}

} // namespace creekdb::storage
