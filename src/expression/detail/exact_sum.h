#pragma once

// The exact sum of doubles: a fixed-point accumulator wide enough for every double, rounded once at the
// end. The result is the correctly rounded sum, so it does not depend on the order of the values or on how they
// were split into chunks, partitions or threads: SUM and AVG over FLOAT and DOUBLE give the same bits whatever
// the memory limit (EE-30, EE-34).
//
// A double is mantissa * 2^(position - 1074), with position in [0, 2045]. Limb i holds the bits from 32 * i up;
// it is an int64 so that 2^31 additions of signed 32-bit pieces cannot overflow it between normalizations.

#include <cstdint>

#include "common/gpu.h"

namespace creekdb::exact_sum {

struct Accumulator {
    static constexpr int LIMBS = 68; // 2045 + 53 bits, plus 2^62 additions; the top one carries the sign
    int64_t limb[LIMBS];
    int64_t nans;
    int64_t positiveInfinities;
    int64_t negativeInfinities;
    int64_t valid; // values added

    GG_HD void clear() {
        for (int i = 0; i < LIMBS; i++) {
            limb[i] = 0;
        }
        nans = positiveInfinities = negativeInfinities = valid = 0;
    }

    GG_HD void add(double value) {
        valid++;
        const uint64_t bits = __builtin_bit_cast(uint64_t, value);
        const bool negative = (bits >> 63) != 0;
        const int exponent = static_cast<int>((bits >> 52) & 0x7ff);
        uint64_t mantissa = bits & ((uint64_t{1} << 52) - 1);
        if (exponent == 0x7ff) {
            if (mantissa != 0) {
                nans++;
            } else if (negative) {
                negativeInfinities++;
            } else {
                positiveInfinities++;
            }
            return;
        }
        int position = 0;
        if (exponent != 0) {
            mantissa |= uint64_t{1} << 52;
            position = exponent - 1;
        }
        const int at = position >> 5;
        const int shift = position & 31;
        const uint64_t low = mantissa << shift;
        const uint64_t high = shift != 0 ? mantissa >> (64 - shift) : 0;
        const int64_t a = static_cast<int64_t>(low & 0xffffffffu);
        const int64_t b = static_cast<int64_t>(low >> 32);
        const int64_t c = static_cast<int64_t>(high);
        if (negative) {
            limb[at] -= a;
            limb[at + 1] -= b;
            limb[at + 2] -= c;
        } else {
            limb[at] += a;
            limb[at + 1] += b;
            limb[at + 2] += c;
        }
    }

    // Every limb but the top one into [0, 2^32).
    GG_HD void normalize() {
        for (int i = 0; i + 1 < LIMBS; i++) {
            const int64_t carry = limb[i] >> 32; // arithmetic: rounds down
            limb[i] -= carry * (int64_t{1} << 32);
            limb[i + 1] += carry;
        }
    }

    // Adds a normalized accumulator.
    GG_HD void merge(const Accumulator& other) {
        for (int i = 0; i < LIMBS; i++) {
            limb[i] += other.limb[i];
        }
        nans += other.nans;
        positiveInfinities += other.positiveInfinities;
        negativeInfinities += other.negativeInfinities;
        valid += other.valid;
    }

    // Rounds to nearest, ties to even. An exact sum of zero is +0.
    GG_HD double round() const {
        if (nans != 0 || (positiveInfinities != 0 && negativeInfinities != 0)) {
            return __builtin_bit_cast(double, uint64_t{0x7ff8000000000000});
        }
        if (positiveInfinities != 0) {
            return __builtin_bit_cast(double, uint64_t{0x7ff0000000000000});
        }
        if (negativeInfinities != 0) {
            return __builtin_bit_cast(double, uint64_t{0xfff0000000000000});
        }
        Accumulator n = *this;
        n.normalize();
        const bool negative = n.limb[LIMBS - 1] < 0;
        if (negative) {
            for (int i = 0; i < LIMBS; i++) {
                n.limb[i] = -n.limb[i];
            }
            n.normalize();
        }
        int top = LIMBS - 1;
        while (top >= 0 && n.limb[top] == 0) {
            top--;
        }
        if (top < 0) {
            return 0.0;
        }
        int highest = top * 32;
        for (uint64_t v = static_cast<uint64_t>(n.limb[top]) >> 1; v != 0; v >>= 1) {
            highest++;
        }
        const int shift = highest > 52 ? highest - 52 : 0;
        uint64_t mantissa = n.bits(shift, 53);
        if (shift > 0 && n.bits(shift - 1, 1) != 0 && ((mantissa & 1) != 0 || n.anyBelow(shift - 1))) {
            mantissa++;
        }
        int exponent = shift + 1;
        if (mantissa >> 53 != 0) {
            mantissa >>= 1;
            exponent++;
        }
        uint64_t out;
        if (mantissa >> 52 == 0) {
            out = mantissa; // subnormal: only when shift == 0
        } else if (exponent >= 0x7ff) {
            out = uint64_t{0x7ff} << 52;
        } else {
            out = (static_cast<uint64_t>(exponent) << 52) | (mantissa & ((uint64_t{1} << 52) - 1));
        }
        return __builtin_bit_cast(double, out | (static_cast<uint64_t>(negative) << 63));
    }

private:
    // `count` <= 53 bits from bit `from` of a non-negative normalized value.
    GG_HD uint64_t bits(int from, int count) const {
        uint64_t out = 0;
        int have = 0;
        for (int i = from >> 5; have < count && i < LIMBS; i++) {
            const int skip = i == (from >> 5) ? from & 31 : 0;
            out |= (static_cast<uint64_t>(limb[i]) >> skip) << have;
            have += 32 - skip;
        }
        return count == 64 ? out : out & ((uint64_t{1} << count) - 1);
    }
    GG_HD bool anyBelow(int to) const {
        for (int i = 0; i < (to >> 5); i++) {
            if (limb[i] != 0) {
                return true;
            }
        }
        return (to & 31) != 0 && (static_cast<uint64_t>(limb[to >> 5]) & ((uint64_t{1} << (to & 31)) - 1)) != 0;
    }
};

// The state of a sum in a column: the accumulator's words in order, one INT64 row each.
constexpr int STATE_ROWS = sizeof(Accumulator) / sizeof(int64_t);

} // namespace creekdb::exact_sum
