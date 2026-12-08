#pragma once

// AVG over a sum kept exactly: host + device.

#include <cstdint>

#include "common/gpu.h"

namespace creekdb {

// |v| as a DOUBLE, rounded once: the bits below the top 64 only say whether anything is there, which
// is all that rounding to 53 bits needs.
GG_HD double roundedOnce(unsigned __int128 v) {
    const auto high = static_cast<uint64_t>(v >> 64);
    if (high == 0) {
        return static_cast<double>(static_cast<uint64_t>(v));
    }
    const int shift = 64 - __builtin_clzll(high);
    const bool sticky = (v & ((static_cast<unsigned __int128>(1) << shift) - 1)) != 0;
    const auto top = static_cast<uint64_t>(v >> shift) | static_cast<uint64_t>(sticky);
    return static_cast<double>(top) * __builtin_ldexp(1.0, shift);
}

// sum / count (count > 0) rounded once to the nearest DOUBLE. Going through a DOUBLE sum would lose the
// integers past 2^53: INT64 max + INT64 min came out 0 instead of -1.
GG_HD double exactAverage(__int128 sum, uint64_t count) {
    using u128 = unsigned __int128;
    const u128 magnitude = sum < 0 ? -static_cast<u128>(sum) : static_cast<u128>(sum);
    // Enough quotient bits to round, with the remainder as one sticky bit. The dividend keeps room: it
    // has at most 127 bits and is only shifted up to as many bits as the count has, plus 62.
    const int countBits = 64 - __builtin_clzll(count);
    const auto high = static_cast<uint64_t>(magnitude >> 64);
    const auto low = static_cast<uint64_t>(magnitude);
    const int sumBits = high ? 128 - __builtin_clzll(high) : low ? 64 - __builtin_clzll(low) : 0;
    const int shift = sumBits - countBits >= 62 ? 0 : 62 - (sumBits - countBits);
    const u128 scaled = magnitude << shift;
    const u128 quotient = scaled / count;
    const bool sticky = scaled % count != 0;
    const double value = __builtin_ldexp(roundedOnce(quotient | static_cast<u128>(sticky)), -shift);
    return sum < 0 ? -value : value;
}

// 10^scale as a DOUBLE: what a DECIMAL's average is divided by.
inline double decimalDivisor(int32_t cudfScale) {
    double divisor = 1;
    for (int32_t i = 0; i < -cudfScale; i++) {
        divisor *= 10;
    }
    return divisor;
}

} // namespace creekdb
