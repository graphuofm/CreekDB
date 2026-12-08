#pragma once

#include <cstdint>

#include "common/gpu.h"

namespace creekdb::temporal {

// Counter-based random numbers (guide/01 §9). A random number is a pure function of
// its key, never of the thread or of the position inside a batch, so a query returns the same
// result no matter which other queries share its batch (legality rule L7).

GG_HD uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static constexpr uint64_t COUNTER_HASH_INIT = 0x243F6A8885A308D3ull;

// H(x1, ..., xm): folds any number of int64 values into one 64-bit random number. Negative values
// are reinterpreted as two's complement uint64.
template<typename... Ts>
GG_HD uint64_t counterHash(Ts... xs) {
    uint64_t h = COUNTER_HASH_INIT;
    ((h = splitmix64(h ^ static_cast<uint64_t>(static_cast<int64_t>(xs)))), ...);
    return h;
}

// Picks an index in [0, n). Requires n < 2^32 (EC-11).
GG_HD uint32_t pick(uint64_t u, uint32_t n) {
    return static_cast<uint32_t>(((u >> 32) * static_cast<uint64_t>(n)) >> 32);
}

// A double uniform in [0, 1) from the top 53 bits of u (EXP sampling).
GG_HD double uniform01(uint64_t u) {
    return static_cast<double>(u >> 11) * 0x1.0p-53;
}

// Key of the j-th draw when sampling from frontier row (q, v, tau) at the given hop. hop, v and tau
// are taken from the input row.
GG_HD uint64_t sampleKey(int64_t rngSeed, int64_t q, int64_t hop, int64_t v, int64_t tau,
    int64_t j) {
    return counterHash(rngSeed, q, hop, v, tau, j);
}

} // namespace creekdb::temporal
