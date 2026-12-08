#pragma once

#include <cstdint>

#include "creekdb/types.h"

// X-macros over the numeric logical types and their physical C++ types.
#define GG_FOR_EACH_INTEGER(X)                                                                     \
    X(INT8, int8_t)                                                                                \
    X(INT16, int16_t)                                                                              \
    X(INT32, int32_t)                                                                              \
    X(INT64, int64_t)                                                                              \
    X(UINT8, uint8_t)                                                                              \
    X(UINT16, uint16_t)                                                                            \
    X(UINT32, uint32_t)                                                                            \
    X(UINT64, uint64_t)

#define GG_FOR_EACH_SIGNED(X)                                                                      \
    X(INT8, int8_t)                                                                                \
    X(INT16, int16_t)                                                                              \
    X(INT32, int32_t)                                                                              \
    X(INT64, int64_t)

#define GG_FOR_EACH_FLOAT(X)                                                                       \
    X(FLOAT, float)                                                                                \
    X(DOUBLE, double)

#define GG_FOR_EACH_NUMERIC(X) GG_FOR_EACH_INTEGER(X) GG_FOR_EACH_FLOAT(X)

namespace creekdb {

// Calls f.template operator()<T>() with the physical type T of a numeric (or BOOL) TypeID.
template<typename F>
decltype(auto) dispatchNumeric(TypeID id, F&& f) {
    switch (id) {
#define GG_CASE(ID, T)                                                                             \
    case TypeID::ID: return f.template operator()<T>();
        GG_FOR_EACH_NUMERIC(GG_CASE)
#undef GG_CASE
    case TypeID::BOOL: return f.template operator()<bool>();
    default: break;
    }
    return f.template operator()<void>();
}

} // namespace creekdb
