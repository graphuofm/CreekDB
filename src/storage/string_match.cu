#include "storage/string_match.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <rmm/device_buffer.hpp>

#include "common/gpu.h"
#include "expression/detail/strings.cuh"

namespace creekdb::storage {

namespace {

// One character as libcudf's regex engine sees it: the packed bytes (compared with literals) and
// the code point it derives from them (used for \s). A lead byte whose character runs past the end
// of the row gives a character that matches nothing.
struct Char {
    uint32_t packed;
    uint32_t codepoint;
    int bytes;
};

__device__ inline Char readChar(const unsigned char* p, int64_t left) {
    unsigned c = p[0];
    int n = 1 + ((c & 0xF0) == 0xF0) + ((c & 0xE0) == 0xE0) + ((c & 0xC0) == 0xC0);
    if (n > left) {
        return Char{0xFFFFFFFFu, 0xFFFFFFFFu, static_cast<int>(left)};
    }
    uint32_t packed = 0;
    for (int i = 0; i < n; i++) {
        packed = (packed << 8) | p[i];
    }
    uint32_t cp;
    if (packed < 0x80) {
        cp = packed;
    } else if (packed < 0xE000) {
        cp = ((packed & 0x1F00) >> 2) | (packed & 0x3F);
    } else if (packed < 0xF00000) {
        cp = ((packed & 0x0F0000) >> 4) | ((packed & 0x3F00) >> 2) | (packed & 0x3F);
    } else {
        cp = ((packed & 0x03000000) >> 6) | ((packed & 0x3F0000) >> 4) | ((packed & 0x3F00) >> 2) |
             (packed & 0x3F);
    }
    return Char{packed, cp, n};
}

// The regex \s: Unicode white space.
__device__ inline bool isSpace(const Char& c) {
    auto u = c.codepoint;
    return (u >= 0x09 && u <= 0x0D) || (u >= 0x1C && u <= 0x20) || u == 0x85 || u == 0xA0 ||
           u == 0x1680 || (u >= 0x2000 && u <= 0x200A) || u == 0x2028 || u == 0x2029 || u == 0x202F ||
           u == 0x205F || u == 0x3000;
}

__device__ inline bool isDigit(const Char& c) {
    return c.packed >= '0' && c.packed <= '9';
}

std::unique_ptr<cudf::column> boolColumn(const cudf::column_view& strings) {
    return cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8}, strings.size(),
        cudf::copy_bitmask(strings, gpu::stream(), gpu::memoryResource()), strings.null_count(),
        gpu::stream(), gpu::memoryResource());
}

template<typename F>
std::unique_ptr<cudf::column> test(const cudf::column_view& strings, F f) {
    auto out = boolColumn(strings);
    if (strings.size() == 0) {
        return out;
    }
    auto in = kernels::strColumn(strings);
    auto* o = out->mutable_view().data<bool>();
    kernels::forEach(strings.size(), [=] __device__(int64_t i) {
        auto row = static_cast<cudf::size_type>(i);
        if (!in.valid(row)) {
            o[i] = false;
            return;
        }
        auto s = in[row];
        o[i] = f(reinterpret_cast<const unsigned char*>(s.data()), static_cast<int64_t>(s.size_bytes()));
    });
    return out;
}

// Up to eight ASCII characters, passed to the kernel by value.
struct Set {
    unsigned char c[8];
    int n;
    __device__ bool has(uint32_t packed) const {
        for (int i = 0; i < n; i++) {
            if (packed == c[i]) {
                return true;
            }
        }
        return false;
    }
};

Set makeSet(const std::string& chars) {
    if (chars.size() > 8) {
        throw RuntimeException("string_match: more than 8 characters in a set.");
    }
    Set s{};
    s.n = static_cast<int>(chars.size());
    for (size_t i = 0; i < chars.size(); i++) {
        s.c[i] = static_cast<unsigned char>(chars[i]);
    }
    return s;
}

} // namespace

std::unique_ptr<cudf::column> containsAnyByte(const cudf::column_view& strings, const std::string& bytes) {
    auto set = makeSet(bytes);
    return test(strings, [=] __device__(const unsigned char* p, int64_t n) {
        for (int64_t i = 0; i < n; i++) {
            if (set.has(p[i])) {
                return true;
            }
        }
        return false;
    });
}

std::unique_ptr<cudf::column> firstAfterSpaceIn(const cudf::column_view& strings, const std::string& chars) {
    auto set = makeSet(chars);
    return test(strings, [=] __device__(const unsigned char* p, int64_t n) {
        for (int64_t i = 0; i < n;) {
            auto c = readChar(p + i, n - i);
            if (!isSpace(c)) {
                return set.has(c.packed);
            }
            i += c.bytes;
        }
        return false;
    });
}

std::unique_ptr<cudf::column> hasExplicitZone(const cudf::column_view& strings) {
    // The pattern as an automaton, every state it can be in kept as a bit.
    enum : uint32_t {
        LEAD = 1u << 0,   // ^\s*
        SIGN = 1u << 1,   // after -?, a digit next
        Y = 1u << 2,      // in the first [0-9]+
        M0 = 1u << 3,     // after the first '-'
        M = 1u << 4,      // in the second [0-9]+
        D0 = 1u << 5,     // after the second '-'
        REST = 1u << 6,   // a digit of the third group seen: in .*, the zone may start
        OFF0 = 1u << 7,   // after [+-]
        OFF = 1u << 8,    // in the offset's hours (accepting)
        MIN0 = 1u << 9,   // after ':'
        MIN = 1u << 10,   // in the offset's minutes (accepting)
        TAIL = 1u << 11,  // after the zone, in \s* (accepting)
    };
    return test(strings, [=] __device__(const unsigned char* p, int64_t n) {
        uint32_t states = LEAD;
        for (int64_t i = 0; i < n && states != 0;) {
            auto c = readChar(p + i, n - i);
            i += c.bytes;
            bool space = isSpace(c), digit = isDigit(c);
            uint32_t next = 0;
            if (states & LEAD) {
                next |= space ? LEAD : 0;
                next |= c.packed == '-' ? SIGN : 0;
                next |= digit ? Y : 0;
            }
            if ((states & SIGN) && digit) next |= Y;
            if (states & Y) {
                next |= digit ? Y : 0;
                next |= c.packed == '-' ? M0 : 0;
            }
            if ((states & M0) && digit) next |= M;
            if (states & M) {
                next |= digit ? M : 0;
                next |= c.packed == '-' ? D0 : 0;
            }
            if ((states & D0) && digit) next |= REST;
            if (states & REST) {
                next |= c.packed != '\n' ? REST : 0;
                next |= (c.packed == 'Z' || c.packed == 'z') ? TAIL : 0;
                next |= (c.packed == '+' || c.packed == '-') ? OFF0 : 0;
            }
            if ((states & OFF0) && digit) next |= OFF;
            if (states & OFF) {
                next |= digit ? OFF : 0;
                next |= c.packed == ':' ? MIN0 : 0;
                next |= space ? TAIL : 0;
            }
            if ((states & MIN0) && digit) next |= MIN;
            if (states & MIN) {
                next |= digit ? MIN : 0;
                next |= space ? TAIL : 0;
            }
            if ((states & TAIL) && space) next |= TAIL;
            states = next;
        }
        return (states & (OFF | MIN | TAIL)) != 0;
    });
}

} // namespace creekdb::storage
