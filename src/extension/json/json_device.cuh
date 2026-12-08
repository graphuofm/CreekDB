#pragma once

// Per-row JSON on the GPU (guide/09 XT-41): one thread handles one document. No recursion, no
// allocation: containers are tracked with a bit stack (up to MAX_DEPTH levels).
//
// Output follows the reference implementation, which re-serializes through a DOM: no white space,
// strings re-escaped (escapes in the input decoded; ", \ and control characters escaped),
// integers that fit 64 bits printed exactly ("-0" becomes "0"), every other number printed as a
// double in the shortest round-trip form: fixed notation for decimal exponents -7 < x < 21
// ("100.0", "0.00001"), scientific otherwise ("1e-7", "1.5e300").

#include <cstdint>

#include <cudf/types.hpp>

#include "expression/detail/float_format.cuh"

namespace creekdb::json {

constexpr int MAX_DEPTH = 1024;

__device__ inline bool isWs(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

__device__ inline const char* skipWs(const char* p, const char* e) {
    while (p < e && isWs(*p)) {
        ++p;
    }
    return p;
}

__device__ inline int hexValue(char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

// p at '"'; returns the position after the closing quote, nullptr if malformed.
__device__ inline const char* skipString(const char* p, const char* e) {
    ++p;
    while (p < e) {
        const auto c = static_cast<unsigned char>(*p);
        if (c == '"') {
            return p + 1;
        }
        if (c < 0x20) {
            return nullptr;
        }
        if (c == '\\') {
            if (++p >= e) {
                return nullptr;
            }
            const char x = *p;
            if (x == 'u') {
                if (e - p < 5) {
                    return nullptr;
                }
                for (int k = 1; k <= 4; ++k) {
                    if (hexValue(p[k]) < 0) {
                        return nullptr;
                    }
                }
                p += 5;
                continue;
            }
            if (x != '"' && x != '\\' && x != '/' && x != 'b' && x != 'f' && x != 'n' && x != 'r' && x != 't') {
                return nullptr;
            }
        }
        ++p;
    }
    return nullptr;
}

__device__ inline bool isDigit(char c) {
    return c >= '0' && c <= '9';
}

// -? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE][+-]?[0-9]+)?
__device__ inline const char* skipNumber(const char* p, const char* e) {
    if (p < e && *p == '-') {
        ++p;
    }
    if (p >= e || !isDigit(*p)) {
        return nullptr;
    }
    if (*p == '0') {
        ++p;
    } else {
        while (p < e && isDigit(*p)) {
            ++p;
        }
    }
    if (p < e && *p == '.') {
        ++p;
        if (p >= e || !isDigit(*p)) {
            return nullptr;
        }
        while (p < e && isDigit(*p)) {
            ++p;
        }
    }
    if (p < e && (*p == 'e' || *p == 'E')) {
        ++p;
        if (p < e && (*p == '+' || *p == '-')) {
            ++p;
        }
        if (p >= e || !isDigit(*p)) {
            return nullptr;
        }
        while (p < e && isDigit(*p)) {
            ++p;
        }
    }
    return p;
}

__device__ inline const char* skipLiteral(const char* p, const char* e, const char* lit) {
    while (*lit) {
        if (p >= e || *p != *lit) {
            return nullptr;
        }
        ++p;
        ++lit;
    }
    return p;
}

// A scalar (string, number, literal) at p; nullptr if malformed.
__device__ inline const char* skipScalar(const char* p, const char* e) {
    switch (*p) {
    case '"': return skipString(p, e);
    case 't': return skipLiteral(p, e, "true");
    case 'f': return skipLiteral(p, e, "false");
    case 'n': return skipLiteral(p, e, "null");
    default: return skipNumber(p, e);
    }
}

// The value starting at p (no leading white space); returns its end, nullptr if malformed.
__device__ inline const char* skipValue(const char* p, const char* e) {
    uint64_t stack[MAX_DEPTH / 64]; // bit set = object
    int depth = 0;
    bool expectValue = true;
    while (true) {
        if (expectValue) {
            p = skipWs(p, e);
            if (p >= e) {
                return nullptr;
            }
            const char c = *p;
            if (c == '{' || c == '[') {
                if (depth == MAX_DEPTH) {
                    return nullptr;
                }
                const bool object = c == '{';
                if (object) {
                    stack[depth / 64] |= uint64_t{1} << (depth % 64);
                } else {
                    stack[depth / 64] &= ~(uint64_t{1} << (depth % 64));
                }
                ++depth;
                p = skipWs(p + 1, e);
                if (p < e && *p == (object ? '}' : ']')) {
                    ++p;
                    --depth;
                    expectValue = false;
                    continue;
                }
                if (object) {
                    if (p >= e || *p != '"' || (p = skipString(p, e)) == nullptr) {
                        return nullptr;
                    }
                    p = skipWs(p, e);
                    if (p >= e || *p != ':') {
                        return nullptr;
                    }
                    ++p;
                }
                continue; // a value follows
            }
            if ((p = skipScalar(p, e)) == nullptr) {
                return nullptr;
            }
            expectValue = false;
            continue;
        }
        if (depth == 0) {
            return p;
        }
        p = skipWs(p, e);
        if (p >= e) {
            return nullptr;
        }
        const bool object = (stack[(depth - 1) / 64] >> ((depth - 1) % 64)) & 1;
        if (*p == ',') {
            p = skipWs(p + 1, e);
            if (object) {
                if (p >= e || *p != '"' || (p = skipString(p, e)) == nullptr) {
                    return nullptr;
                }
                p = skipWs(p, e);
                if (p >= e || *p != ':') {
                    return nullptr;
                }
                ++p;
            }
            expectValue = true;
            continue;
        }
        if (*p == (object ? '}' : ']')) {
            ++p;
            --depth;
            continue;
        }
        return nullptr;
    }
}

// The single value of a document [b, e) (white space around it allowed): [vb, ve).
__device__ inline bool parseDocument(const char* b, const char* e, const char*& vb, const char*& ve) {
    vb = skipWs(b, e);
    if (vb >= e) {
        return false;
    }
    ve = skipValue(vb, e);
    return ve != nullptr && skipWs(ve, e) == e;
}

// ---------------------------------------------------------------------------------------- strings

__device__ inline int utf8Encode(uint32_t cp, char* out) {
    if (cp < 0x80) {
        out[0] = static_cast<char>(cp);
        return 1;
    }
    if (cp < 0x800) {
        out[0] = static_cast<char>(0xC0 | (cp >> 6));
        out[1] = static_cast<char>(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = static_cast<char>(0xE0 | (cp >> 12));
        out[1] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out[2] = static_cast<char>(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = static_cast<char>(0xF0 | (cp >> 18));
    out[1] = static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out[2] = static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out[3] = static_cast<char>(0x80 | (cp & 0x3F));
    return 4;
}

__device__ inline uint32_t hex4(const char* p) {
    return static_cast<uint32_t>(hexValue(p[0]) << 12 | hexValue(p[1]) << 8 | hexValue(p[2]) << 4 | hexValue(p[3]));
}

// Decodes the next unit of a validated string body starting at p (after the opening quote): writes
// its UTF-8 bytes to buf, returns their count and advances p; 0 at the closing quote.
__device__ inline int decodeNext(const char*& p, char* buf) {
    const char c = *p;
    if (c == '"') {
        return 0;
    }
    if (c != '\\') {
        buf[0] = c;
        ++p;
        return 1;
    }
    const char x = p[1];
    p += 2;
    switch (x) {
    case 'b': buf[0] = '\b'; return 1;
    case 'f': buf[0] = '\f'; return 1;
    case 'n': buf[0] = '\n'; return 1;
    case 'r': buf[0] = '\r'; return 1;
    case 't': buf[0] = '\t'; return 1;
    case 'u': {
        uint32_t cp = hex4(p);
        p += 4;
        if (cp >= 0xD800 && cp < 0xDC00 && p[0] == '\\' && p[1] == 'u') {
            const uint32_t low = hex4(p + 2);
            if (low >= 0xDC00 && low < 0xE000) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                p += 6;
            }
        }
        return utf8Encode(cp, buf);
    }
    default: buf[0] = x; return 1; // " \ /
    }
}

// The decoded text of the string at p (at '"'): its length, written to out when not null.
__device__ inline int decodeString(const char* p, char* out) {
    ++p;
    char buf[4];
    int len = 0;
    while (int n = decodeNext(p, buf)) {
        for (int k = 0; k < n; ++k) {
            if (out) {
                out[len] = buf[k];
            }
            ++len;
        }
    }
    return len;
}

// Does the string at p (at '"') decode to [t, t + n)?
__device__ inline bool stringEquals(const char* p, const char* t, int n) {
    ++p;
    char buf[4];
    int pos = 0;
    while (int k = decodeNext(p, buf)) {
        for (int j = 0; j < k; ++j, ++pos) {
            if (pos >= n || t[pos] != buf[j]) {
                return false;
            }
        }
    }
    return pos == n;
}

// Bytes of [s, s + n) as a JSON string body (without quotes), written to out when not null.
// Escapes ", \ and control characters like the reference: \b \f \n \r \t, \u00XX for the rest.
// Up to 6x the input, so the length is 64 bits (security review M-5); makeStrings rejects a row
// above 2^31-1 bytes before anything is written.
__device__ inline int64_t escapeBytes(const char* s, int n, char* out) {
    int64_t len = 0;
    auto put = [&](char c) {
        if (out) {
            out[len] = c;
        }
        ++len;
    };
    for (int i = 0; i < n; ++i) {
        const auto c = static_cast<unsigned char>(s[i]);
        switch (c) {
        case '"': put('\\'); put('"'); break;
        case '\\': put('\\'); put('\\'); break;
        case '\b': put('\\'); put('b'); break;
        case '\f': put('\\'); put('f'); break;
        case '\n': put('\\'); put('n'); break;
        case '\r': put('\\'); put('r'); break;
        case '\t': put('\\'); put('t'); break;
        default:
            if (c < 0x20) {
                const char* hex = "0123456789abcdef";
                put('\\'); put('u'); put('0'); put('0'); put(hex[c >> 4]); put(hex[c & 15]);
            } else {
                put(static_cast<char>(c));
            }
        }
    }
    return len;
}

// ---------------------------------------------------------------------------------------- numbers

__device__ const double POW10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

// A validated JSON number token as a double: exact (Clinger's fast path) when the significand has
// at most 19 digits that fit 2^53 and |exponent| <= 22, else via pow (may differ in the last bit).
__device__ inline double numberValue(const char* p, const char* e) {
    bool negative = false;
    if (*p == '-') {
        negative = true;
        ++p;
    }
    uint64_t mantissa = 0;
    int digits = 0;
    int exp10 = 0;
    while (p < e && isDigit(*p)) {
        if (digits < 19) {
            mantissa = mantissa * 10 + static_cast<uint64_t>(*p - '0');
            digits += mantissa != 0;
        } else {
            ++exp10;
        }
        ++p;
    }
    if (p < e && *p == '.') {
        ++p;
        while (p < e && isDigit(*p)) {
            if (digits < 19) {
                mantissa = mantissa * 10 + static_cast<uint64_t>(*p - '0');
                digits += mantissa != 0;
                --exp10;
            }
            ++p;
        }
    }
    if (p < e && (*p == 'e' || *p == 'E')) {
        ++p;
        bool en = false;
        if (*p == '+' || *p == '-') {
            en = *p == '-';
            ++p;
        }
        int x = 0;
        while (p < e && isDigit(*p)) {
            if (x < 100000) {
                x = x * 10 + (*p - '0');
            }
            ++p;
        }
        exp10 += en ? -x : x;
    }
    double v;
    if (mantissa == 0) {
        v = 0;
    } else if (mantissa <= (uint64_t{1} << 53) && exp10 >= -22 && exp10 <= 22) {
        v = static_cast<double>(mantissa);
        v = exp10 < 0 ? v / POW10[-exp10] : v * POW10[exp10];
    } else {
        v = static_cast<double>(mantissa) * pow(10.0, static_cast<double>(exp10));
    }
    return negative ? -v : v;
}

// A double as the reference writes JSON numbers; at most 32 characters. NaN / infinity: null.
__device__ inline int formatDouble(double v, char* out) {
    int len = 0;
    auto put = [&](char c) {
        if (out) {
            out[len] = c;
        }
        ++len;
    };
    uint64_t bits;
    memcpy(&bits, &v, 8);
    const bool negative = bits >> 63;
    const int be = static_cast<int>((bits >> 52) & 0x7ff);
    const uint64_t frac = bits & ((uint64_t{1} << 52) - 1);
    if (be == 0x7ff) {
        put('n'); put('u'); put('l'); put('l');
        return len;
    }
    if (negative) {
        put('-');
    }
    const uint64_t f = be == 0 ? frac : frac | (uint64_t{1} << 52);
    if (f == 0) {
        put('0'); put('.'); put('0');
        return len;
    }
    const int ex = be == 0 ? -1074 : be - 1075;
    char d[32];
    int k;
    const int n = floatfmt::shortestDigits(f, ex, frac == 0 && be > 1, negative ? -v : v, d, k);
    const int x = k - 1; // scientific exponent
    if (x > -7 && x < 21) {
        if (k <= 0) {
            put('0'); put('.');
            for (int i = 0; i < -k; ++i) {
                put('0');
            }
            for (int i = 0; i < n; ++i) {
                put(d[i]);
            }
        } else if (k < n) {
            for (int i = 0; i < k; ++i) {
                put(d[i]);
            }
            put('.');
            for (int i = k; i < n; ++i) {
                put(d[i]);
            }
        } else {
            for (int i = 0; i < n; ++i) {
                put(d[i]);
            }
            for (int i = n; i < k; ++i) {
                put('0');
            }
            put('.'); put('0');
        }
        return len;
    }
    put(d[0]);
    if (n > 1) {
        put('.');
        for (int i = 1; i < n; ++i) {
            put(d[i]);
        }
    }
    put('e');
    int ax = x;
    if (x < 0) {
        put('-');
        ax = -x;
    }
    char rev[4];
    int m = 0;
    do {
        rev[m++] = static_cast<char>('0' + ax % 10);
        ax /= 10;
    } while (ax);
    while (m) {
        put(rev[--m]);
    }
    return len;
}

// Unsigned decimal digits of v, written to out when not null.
__device__ inline int formatUnsigned(uint64_t v, char* out) {
    char rev[20];
    int m = 0;
    do {
        rev[m++] = static_cast<char>('0' + v % 10);
        v /= 10;
    } while (v);
    if (out) {
        for (int i = 0; i < m; ++i) {
            out[i] = rev[m - 1 - i];
        }
    }
    return m;
}

__device__ inline int formatSigned(int64_t v, char* out) {
    if (v >= 0) {
        return formatUnsigned(static_cast<uint64_t>(v), out);
    }
    if (out) {
        out[0] = '-';
    }
    return 1 + formatUnsigned(static_cast<uint64_t>(0) - static_cast<uint64_t>(v), out ? out + 1 : nullptr);
}

// A validated number token re-printed like the reference.
__device__ inline int writeNumber(const char* p, const char* e, char* out) {
    bool integral = true;
    for (const char* q = p; q < e; ++q) {
        if (*q == '.' || *q == 'e' || *q == 'E') {
            integral = false;
            break;
        }
    }
    if (integral) {
        const bool negative = *p == '-';
        const char* q = negative ? p + 1 : p;
        unsigned __int128 m = 0;
        bool fits = true;
        for (; q < e; ++q) {
            m = m * 10 + static_cast<unsigned>(*q - '0');
            if (m > static_cast<unsigned __int128>(UINT64_MAX)) {
                fits = false;
                break;
            }
        }
        if (fits && !negative) {
            return formatUnsigned(static_cast<uint64_t>(m), out);
        }
        if (fits && m <= (static_cast<unsigned __int128>(1) << 63)) {
            if (m == 0) {
                return formatUnsigned(0, out); // -0
            }
            if (out) {
                out[0] = '-';
            }
            return 1 + formatUnsigned(static_cast<uint64_t>(m), out ? out + 1 : nullptr);
        }
    }
    return formatDouble(numberValue(p, e), out);
}

// The value [vb, ve) (validated) re-serialized; length, written to out when not null.
__device__ inline int64_t writeValue(const char* vb, const char* ve, char* out) {
    int64_t len = 0;
    const char* p = vb;
    char buf[4];
    while (p < ve) {
        const char c = *p;
        if (isWs(c)) {
            ++p;
            continue;
        }
        if (c == '"') {
            if (out) {
                out[len] = '"';
            }
            ++len;
            const char* q = p + 1;
            while (int n = decodeNext(q, buf)) {
                len += escapeBytes(buf, n, out ? out + len : nullptr);
            }
            if (out) {
                out[len] = '"';
            }
            ++len;
            p = q + 1;
            continue;
        }
        if (c == '-' || isDigit(c)) {
            const char* q = skipNumber(p, ve);
            len += writeNumber(p, q, out ? out + len : nullptr);
            p = q;
            continue;
        }
        if (c == 't' || c == 'f' || c == 'n') {
            const int n = c == 'f' ? 5 : 4;
            for (int i = 0; i < n; ++i) {
                if (out) {
                    out[len + i] = p[i];
                }
            }
            len += n;
            p += n;
            continue;
        }
        if (out) {
            out[len] = c; // { } [ ] , :
        }
        ++len;
        ++p;
    }
    return len;
}

// ------------------------------------------------------------------------------------------ paths

// One step of a path: a key, which also selects the element of that number in an array.
struct PathStep {
    int32_t offset; // into the path's text
    int32_t length;
    int64_t index;  // -1 when the step is not a number
};

struct DevicePath {
    const PathStep* steps = nullptr;
    int count = 0;
    const char* text = nullptr;
};

// Moves [vb, ve) to the member or element named by `step`; false if there is none.
__device__ inline bool step(const char*& vb, const char*& ve, const PathStep& s, const char* text) {
    const char* e = ve;
    if (*vb == '{') {
        const char* p = skipWs(vb + 1, e);
        if (*p == '}') {
            return false;
        }
        while (true) {
            const char* key = p;
            p = skipWs(skipString(p, e), e) + 1; // past ':'
            p = skipWs(p, e);
            const char* valueEnd = skipValue(p, e);
            if (stringEquals(key, text + s.offset, s.length)) {
                vb = p;
                ve = valueEnd;
                return true;
            }
            p = skipWs(valueEnd, e);
            if (*p != ',') {
                return false;
            }
            p = skipWs(p + 1, e);
        }
    }
    if (*vb == '[' && s.index >= 0) {
        const char* p = skipWs(vb + 1, e);
        if (*p == ']') {
            return false;
        }
        for (int64_t i = 0;; ++i) {
            const char* valueEnd = skipValue(p, e);
            if (i == s.index) {
                vb = p;
                ve = valueEnd;
                return true;
            }
            p = skipWs(valueEnd, e);
            if (*p != ',') {
                return false;
            }
            p = skipWs(p + 1, e);
        }
    }
    return false;
}

__device__ inline bool navigate(const char*& vb, const char*& ve, const DevicePath& path) {
    for (int i = 0; i < path.count; ++i) {
        if (!step(vb, ve, path.steps[i], path.text)) {
            return false;
        }
    }
    return true;
}

} // namespace creekdb::json
