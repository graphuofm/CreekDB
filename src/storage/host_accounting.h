#pragma once

#include <cstdint>
#include <utility>

// Host memory that operators use for intermediate results (spilled partitions, EE-30) counts
// against the buffer pool (ST-14): while such a ticket lives, cached host copies make room for it.
namespace creekdb::storage {

class IntermediateHostBytes {
public:
    IntermediateHostBytes() = default;
    explicit IntermediateHostBytes(uint64_t bytes);
    IntermediateHostBytes(IntermediateHostBytes&& other) noexcept : bytes_(std::exchange(other.bytes_, 0)) {}
    IntermediateHostBytes& operator=(IntermediateHostBytes&& other) noexcept {
        std::swap(bytes_, other.bytes_);
        return *this;
    }
    ~IntermediateHostBytes();

private:
    uint64_t bytes_ = 0;
};

uint64_t intermediateHostBytes();
// The most held at any moment since the process started.
uint64_t intermediateHostPeak();

} // namespace creekdb::storage
