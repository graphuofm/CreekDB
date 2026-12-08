#include <cstdint>

#include <gtest/gtest.h>
#include "temporal/counter_rng.h"

using namespace creekdb::temporal;

// Test vectors of spec 01 §9 (TS-T06). Implementations must match bit for bit.
TEST(TemporalRngTest, SpecVectors) {
    EXPECT_EQ(splitmix64(0), 0xe220a8397b1dcdafull);
    EXPECT_EQ(counterHash(0, 0), 0x93a9bdb51e5d5285ull);
    EXPECT_EQ(counterHash(42, 0, 0, 0, 0, 0), 0x1cf1d2a64ca6803eull);
    EXPECT_EQ(counterHash(1, 2, 3, 4, 5, 6), 0xf94f17cbe64a80eeull);
    EXPECT_EQ(counterHash(7, 0, 0, 3, INT64_MIN, 0), 0x294999654c7b8eccull);
    EXPECT_EQ(pick(0xffffffffffffffffull, 10), 9u);
    EXPECT_EQ(pick(0, 10), 0u);
}

// The step keys of the QY-06 walk vector, q = 0, rng_seed = 42.
TEST(TemporalRngTest, WalkStepKeys) {
    EXPECT_EQ(sampleKey(42, 0, 0, 0, 0, 0), 0x1cf1d2a64ca6803eull);
    EXPECT_EQ(sampleKey(42, 0, 1, 1, 1, 0), 0x79aa50ae4804b216ull);
    EXPECT_EQ(sampleKey(42, 0, 2, 2, 2, 0), 0xb14bf3a150857395ull);
    EXPECT_EQ(pick(0x1cf1d2a64ca6803eull, 2), 0u);
    EXPECT_EQ(pick(0x79aa50ae4804b216ull, 2), 0u);
    EXPECT_EQ(pick(0xb14bf3a150857395ull, 2), 1u);
}

TEST(TemporalRngTest, PickStaysInRange) {
    for (uint32_t n = 1; n < 200; ++n) {
        for (int64_t j = 0; j < 200; ++j) {
            EXPECT_LT(pick(counterHash(n, j), n), n);
        }
    }
}
