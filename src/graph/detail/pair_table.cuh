#pragma once

// GPU open-addressing hash table keyed by uint64 (a packed (source, vertex) pair), with a few
// int64 payload fields per slot. Linear probing, lock-free inserts by atomicCAS on the key;
// payloads are updated with atomics by the callers. The host side keeps the load factor <= 1/2
// (reserve() rehashes).

#include <cstdint>
#include <vector>

#include <rmm/device_uvector.hpp>

#include "graph/detail/device_utils.cuh"

namespace creekdb::graph::detail {

constexpr uint64_t kEmptyKey = ~uint64_t{0};
constexpr int kMaxTableFields = 3;

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

struct PairTableView {
    unsigned long long* keys = nullptr;
    int64_t* fields[kMaxTableFields] = {nullptr, nullptr, nullptr};
    uint64_t mask = 0; // capacity - 1
    // Dense table: every key in [0, capacity) has its own slot (slot = key, no keys array).
    bool dense = false;

    // Slot holding key, inserting the key if absent.
    __device__ int64_t insert(uint64_t key) const {
        if (dense) {
            return static_cast<int64_t>(key);
        }
        uint64_t slot = mix64(key) & mask;
        while (true) {
            unsigned long long k = *reinterpret_cast<volatile unsigned long long*>(&keys[slot]);
            if (k == key) {
                return static_cast<int64_t>(slot);
            }
            if (k == kEmptyKey) {
                unsigned long long old = atomicCAS(&keys[slot], kEmptyKey, key);
                if (old == kEmptyKey || old == key) {
                    return static_cast<int64_t>(slot);
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    // Slot holding key, or -1.
    __device__ int64_t find(uint64_t key) const {
        if (dense) {
            return static_cast<int64_t>(key);
        }
        uint64_t slot = mix64(key) & mask;
        while (true) {
            unsigned long long k = keys[slot];
            if (k == key) {
                return static_cast<int64_t>(slot);
            }
            if (k == kEmptyKey) {
                return -1;
            }
            slot = (slot + 1) & mask;
        }
    }
};

static __global__ void pairTableRehash(PairTableView from, uint64_t fromCapacity, PairTableView to,
    int numFields) {
    GG_GRID_STRIDE(i, static_cast<int64_t>(fromCapacity)) {
        uint64_t key = from.keys[i];
        if (key != kEmptyKey) {
            int64_t slot = to.insert(key);
            for (int f = 0; f < numFields; f++) {
                to.fields[f][slot] = from.fields[f][i];
            }
        }
    }
}

class PairTable {
public:
    // fieldInit: initial value of each payload field (at most kMaxTableFields).
    explicit PairTable(std::vector<int64_t> fieldInit)
        : keys_(deviceVector<unsigned long long>(0)), init_(std::move(fieldInit)) {
        for (size_t f = 0; f < init_.size(); f++) {
            fields_.push_back(deviceVector<int64_t>(0));
        }
    }

    // A dense table for keys [0, size): fields only, no hashing (when the key space is small).
    void makeDense(uint64_t size) {
        dense_ = true;
        capacity_ = size;
        keys_ = deviceVector<unsigned long long>(0);
        for (auto& f : fields_) {
            f = deviceVector<int64_t>(size);
        }
        fill();
    }
    bool dense() const { return dense_; }

    // Makes room for numKeys keys in total at load factor <= 1/2.
    void reserve(int64_t numKeys) {
        if (dense_) {
            return;
        }
        uint64_t needed = 16;
        while (needed < static_cast<uint64_t>(numKeys) * 2) {
            needed <<= 1;
        }
        if (needed <= capacity_) {
            return;
        }
        PairTable bigger(init_);
        bigger.allocate(needed);
        if (capacity_ > 0) {
            pairTableRehash<<<gridFor(capacity_), kBlock, 0, stream().get()>>>(view(), capacity_,
                bigger.view(), static_cast<int>(init_.size()));
            checkLaunch();
        }
        *this = std::move(bigger);
    }

    // Empties the table, keeping its capacity.
    void clear() {
        if (capacity_ > 0) {
            fill();
        }
    }

    PairTableView view() {
        PairTableView v;
        v.keys = keys_.data();
        for (size_t f = 0; f < fields_.size(); f++) {
            v.fields[f] = fields_[f].data();
        }
        v.mask = capacity_ == 0 ? 0 : capacity_ - 1;
        v.dense = dense_;
        return v;
    }
    uint64_t capacity() const { return capacity_; }

    PairTable(PairTable&&) noexcept = default;
    PairTable& operator=(PairTable&&) noexcept = default;

private:
    void allocate(uint64_t capacity) {
        capacity_ = capacity;
        keys_ = deviceVector<unsigned long long>(capacity);
        for (auto& f : fields_) {
            f = deviceVector<int64_t>(capacity);
        }
        fill();
    }
    void fill();

    rmm::device_uvector<unsigned long long> keys_;
    std::vector<rmm::device_uvector<int64_t>> fields_;
    std::vector<int64_t> init_;
    uint64_t capacity_ = 0;
    bool dense_ = false;
};

static __global__ void pairTableFill(unsigned long long* keys, int64_t* f0, int64_t v0, int64_t* f1,
    int64_t v1, int64_t* f2, int64_t v2, int64_t n) {
    GG_GRID_STRIDE(i, n) {
        if (keys) keys[i] = kEmptyKey;
        if (f0) f0[i] = v0;
        if (f1) f1[i] = v1;
        if (f2) f2[i] = v2;
    }
}

inline void PairTable::fill() {
    auto v = view();
    pairTableFill<<<gridFor(capacity_), kBlock, 0, stream().get()>>>(
        dense_ ? nullptr : keys_.data(), v.fields[0],
        init_.size() > 0 ? init_[0] : 0, v.fields[1], init_.size() > 1 ? init_[1] : 0,
        v.fields[2], init_.size() > 2 ? init_[2] : 0, static_cast<int64_t>(capacity_));
    checkLaunch();
}

} // namespace creekdb::graph::detail
