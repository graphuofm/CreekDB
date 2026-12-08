#pragma once

// Shortest round-trip text of FLOAT / DOUBLE values, identical to std::to_chars(first, last, v)
// (fixed or scientific, whichever is shorter, fixed on a tie) followed by Value::toString's ".0"
// for integral fixed output. Digits come from Ryu; big integers only print integers wider than their
// shortest digits. Device code only.

#include <cmath>
#include <cstdint>
#include <cstring>

#include "common/gpu.h"

namespace creekdb::floatfmt {

constexpr int LIMBS = 34; // 1088 bits: every finite double

struct Big {
    uint32_t w[LIMBS];
    int n; // used limbs

    GG_HD void set(uint64_t v) {
        n = 0;
        while (v) {
            w[n++] = static_cast<uint32_t>(v);
            v >>= 32;
        }
    }
    GG_HD void shiftLeft(int bits) {
        if (n == 0 || bits == 0) {
            return;
        }
        const int words = bits / 32;
        const int rest = bits % 32;
        if (rest) {
            uint32_t carry = 0;
            for (int i = 0; i < n; i++) {
                const uint32_t v = w[i];
                w[i] = (v << rest) | carry;
                carry = v >> (32 - rest);
            }
            if (carry) {
                w[n++] = carry;
            }
        }
        if (words) {
            for (int i = n - 1; i >= 0; i--) {
                w[i + words] = w[i];
            }
            for (int i = 0; i < words; i++) {
                w[i] = 0;
            }
            n += words;
        }
    }
    // this /= d; returns the remainder.
    GG_HD uint32_t divSmall(uint32_t d) {
        uint64_t rem = 0;
        for (int i = n - 1; i >= 0; i--) {
            const uint64_t cur = (rem << 32) | w[i];
            w[i] = static_cast<uint32_t>(cur / d);
            rem = cur % d;
        }
        while (n > 0 && w[n - 1] == 0) {
            n--;
        }
        return static_cast<uint32_t>(rem);
    }
};

// ---------------------------------------------------------------------------------------------
// Ryu (Ulf Adams, "Ryu: fast float-to-string conversion", PLDI 2018): the value and the bounds of
// its rounding interval are scaled by a 125-bit power of five, then digits are removed while the
// interval still separates them.

#include "expression/detail/ryu_tables.inc"

constexpr int POW5_BITS = 125;

__device__ inline int pow5Bits(int e) {
    return static_cast<int>((static_cast<uint32_t>(e) * 1217359) >> 19) + 1;
}
__device__ inline int log10Pow2(int e) {
    return static_cast<int>((static_cast<uint32_t>(e) * 78913) >> 18);
}
__device__ inline int log10Pow5(int e) {
    return static_cast<int>((static_cast<uint32_t>(e) * 732923) >> 20);
}
// floor(m * factor / 2^shift); shift >= 64, m < 2^55.
__device__ inline uint64_t mulShift(uint64_t m, const uint64_t* factor, int shift) {
    using u128 = unsigned __int128;
    const u128 low = static_cast<u128>(m) * factor[0];
    const u128 high = static_cast<u128>(m) * factor[1];
    return static_cast<uint64_t>(((low >> 64) + high) >> (shift - 64));
}
__device__ inline bool multipleOfPow5(uint64_t v, int p) {
    // 5^-1 mod 2^64: v is a multiple of 5 exactly when v * inverse stays below 2^64 / 5.
    constexpr uint64_t inverse = 0xcccccccccccccccdULL;
    constexpr uint64_t limit = 0x3333333333333333ULL;
    for (int i = 0; i < p; i++) {
        v *= inverse;
        if (v > limit) {
            return false;
        }
    }
    return true;
}
__device__ inline bool multipleOfPow2(uint64_t v, int p) {
    return (v & ((uint64_t{1} << p) - 1)) == 0;
}

// Shortest digits of f * 2^e (f > 0): writes digits (no leading zeros) and returns their count; the
// value is 0.d1d2... * 10^k. closerBelow: f is a power of two, so the next value below is half as
// far as the next one above.
__device__ inline int shortestDigits(uint64_t f, int e, bool closerBelow, double, char* digits, int& k) {
    const int e2 = e - 2;
    const bool even = (f & 1) == 0;
    const uint64_t mv = 4 * f;
    const int mmShift = closerBelow ? 0 : 1;
    uint64_t vr, vp, vm;
    int e10;
    bool vmTrailingZeros = false, vrTrailingZeros = false;
    if (e2 >= 0) {
        const int q = log10Pow2(e2) - (e2 > 3 ? 1 : 0);
        e10 = q;
        const int shift = POW5_BITS + pow5Bits(q) - 1 - e2 + q;
        const uint64_t* factor = POW5_INV[q];
        vr = mulShift(mv, factor, shift);
        vp = mulShift(mv + 2, factor, shift);
        vm = mulShift(mv - 1 - mmShift, factor, shift);
        if (q <= 21) {
            // At most one of the three is a multiple of 5.
            if (mv % 5 == 0) {
                vrTrailingZeros = multipleOfPow5(mv, q);
            } else if (even) {
                vmTrailingZeros = multipleOfPow5(mv - 1 - mmShift, q);
            } else if (multipleOfPow5(mv + 2, q)) {
                vp--;
            }
        }
    } else {
        const int q = log10Pow5(-e2) - (-e2 > 1 ? 1 : 0);
        e10 = q + e2;
        const int i = -e2 - q;
        const int shift = q - (pow5Bits(i) - POW5_BITS);
        const uint64_t* factor = POW5[i];
        vr = mulShift(mv, factor, shift);
        vp = mulShift(mv + 2, factor, shift);
        vm = mulShift(mv - 1 - mmShift, factor, shift);
        if (q <= 1) {
            // mv has two trailing zero bits, mv + 2 one, mv - 1 - mmShift one exactly if mmShift.
            vrTrailingZeros = true;
            if (even) {
                vmTrailingZeros = mmShift == 1;
            } else {
                vp--;
            }
        } else if (q < 63) {
            vrTrailingZeros = multipleOfPow2(mv, q);
        }
    }
    int removed = 0;
    int lastRemoved = 0;
    while (vp / 10 > vm / 10) {
        vmTrailingZeros = vmTrailingZeros && vm % 10 == 0;
        vrTrailingZeros = vrTrailingZeros && lastRemoved == 0;
        lastRemoved = static_cast<int>(vr % 10);
        vr /= 10;
        vp /= 10;
        vm /= 10;
        removed++;
    }
    if (vmTrailingZeros) {
        while (vm % 10 == 0) {
            vrTrailingZeros = vrTrailingZeros && lastRemoved == 0;
            lastRemoved = static_cast<int>(vr % 10);
            vr /= 10;
            vp /= 10;
            vm /= 10;
            removed++;
        }
    }
    if (vrTrailingZeros && lastRemoved == 5 && vr % 2 == 0) {
        lastRemoved = 4; // exactly halfway: round to even
    }
    uint64_t output = vr + (((vr == vm && (!even || !vmTrailingZeros)) || lastRemoved >= 5) ? 1 : 0);
    char reversed[24];
    int n = 0;
    while (output > 0) {
        reversed[n++] = static_cast<char>('0' + output % 10);
        output /= 10;
    }
    for (int i = 0; i < n; i++) {
        digits[i] = reversed[n - 1 - i];
    }
    k = e10 + removed + n;
    return n;
}

// Text as Value::toString prints it; returns the length (at most 32 characters).
__device__ inline int formatShortest(uint64_t f, int e, bool closerBelow, double v, bool negative, char* out) {
    int len = 0;
    if (negative) {
        out[len++] = '-';
    }
    if (f == 0) {
        out[len++] = '0';
        out[len++] = '.';
        out[len++] = '0';
        return len;
    }
    char d[32];
    int k;
    const int n = shortestDigits(f, e, closerBelow, v, d, k);
    // Lengths of the fixed and scientific forms.
    const int fixedLen = k <= 0 ? 2 + (-k) + n : (k < n ? n + 1 : k);
    const int x = k - 1;
    const int ax = x < 0 ? -x : x;
    const int expDigits = ax >= 100 ? 3 : 2;
    const int sciLen = n + (n > 1 ? 1 : 0) + 2 + expDigits;
    if (fixedLen <= sciLen) {
        if (k <= 0) {
            out[len++] = '0';
            out[len++] = '.';
            for (int i = 0; i < -k; i++) {
                out[len++] = '0';
            }
            for (int i = 0; i < n; i++) {
                out[len++] = d[i];
            }
        } else if (k < n) {
            for (int i = 0; i < k; i++) {
                out[len++] = d[i];
            }
            out[len++] = '.';
            for (int i = k; i < n; i++) {
                out[len++] = d[i];
            }
        } else if (e >= 0) {
            // An integer wider than its shortest digits: like std::to_chars, print it exactly
            // (same length, no difference to the value).
            Big v;
            v.set(f);
            v.shiftLeft(e);
            char rev[400];
            int m = 0;
            while (v.n > 0) {
                uint32_t chunk = v.divSmall(1000000000u);
                for (int i = 0; i < 9; i++) {
                    rev[m++] = static_cast<char>('0' + chunk % 10);
                    chunk /= 10;
                }
            }
            while (m > 1 && rev[m - 1] == '0') {
                m--;
            }
            for (int i = m - 1; i >= 0; i--) {
                out[len++] = rev[i];
            }
            out[len++] = '.';
            out[len++] = '0';
        } else {
            for (int i = 0; i < n; i++) {
                out[len++] = d[i];
            }
            for (int i = n; i < k; i++) {
                out[len++] = '0';
            }
            out[len++] = '.';
            out[len++] = '0';
        }
        return len;
    }
    out[len++] = d[0];
    if (n > 1) {
        out[len++] = '.';
        for (int i = 1; i < n; i++) {
            out[len++] = d[i];
        }
    }
    out[len++] = 'e';
    out[len++] = x < 0 ? '-' : '+';
    if (expDigits == 3) {
        out[len++] = static_cast<char>('0' + ax / 100);
    }
    out[len++] = static_cast<char>('0' + ax / 10 % 10);
    out[len++] = static_cast<char>('0' + ax % 10);
    return len;
}

__device__ inline int specialText(bool nan, bool inf, bool negative, char* out) {
    int len = 0;
    if (nan) {
        out[len++] = 'n';
        out[len++] = 'a';
        out[len++] = 'n';
        return len;
    }
    if (negative) {
        out[len++] = '-';
    }
    out[len++] = 'i';
    out[len++] = 'n';
    out[len++] = 'f';
    (void)inf;
    return len;
}

__device__ inline int formatDouble(double v, char* out) {
    uint64_t bits;
    memcpy(&bits, &v, 8);
    const bool negative = bits >> 63;
    const int be = static_cast<int>((bits >> 52) & 0x7ff);
    const uint64_t frac = bits & ((uint64_t{1} << 52) - 1);
    if (be == 0x7ff) {
        return specialText(frac != 0, frac == 0, negative, out);
    }
    const uint64_t f = be == 0 ? frac : frac | (uint64_t{1} << 52);
    const int e = be == 0 ? -1074 : be - 1075;
    return formatShortest(f, e, frac == 0 && be > 1, negative ? -v : v, negative, out);
}

__device__ inline int formatFloat(float v, char* out) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    const bool negative = bits >> 31;
    const int be = static_cast<int>((bits >> 23) & 0xff);
    const uint32_t frac = bits & ((1u << 23) - 1);
    if (be == 0xff) {
        return specialText(frac != 0, frac == 0, negative, out);
    }
    const uint64_t f = be == 0 ? frac : frac | (1u << 23);
    const int e = be == 0 ? -149 : be - 150;
    return formatShortest(f, e, frac == 0 && be > 1, negative ? -static_cast<double>(v) : v, negative, out);
}

} // namespace creekdb::floatfmt
