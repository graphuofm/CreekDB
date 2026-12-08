#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "creekdb/types.h"

namespace creekdb {

// A single value on the host: query literals and parameters, and cells of a QueryResult.
// Fixed-width types keep their bytes inline (INT128 / UINT128 as __int128 / unsigned __int128,
// timestamps as int64 in their unit); STRING, BLOB and UUID keep text; nested types (LIST, ARRAY,
// STRUCT, MAP, INTERVAL, PERIOD, NODE, REL, PATH) keep one child Value per element or field, in the
// field order of the type. UNION keeps the UINT8 tag (index of the active member) as child 0 and
// one child per member after it.
class Value {
public:
    Value() = default; // NULL of type ANY
    static Value null(LogicalType type);

    Value(bool v);               // NOLINT(google-explicit-constructor)
    Value(int64_t v);            // NOLINT(google-explicit-constructor)
    Value(double v);             // NOLINT(google-explicit-constructor)
    Value(std::string v);        // NOLINT(google-explicit-constructor)
    Value(const char* v);        // NOLINT(google-explicit-constructor)

    template<typename T>
    static Value fixed(LogicalType type, T v) {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 16);
        Value result;
        result.type_ = std::move(type);
        result.null_ = false;
        std::memcpy(result.raw_.data(), &v, sizeof(T));
        return result;
    }
    static Value text(LogicalType type, std::string v);
    static Value nested(LogicalType type, std::vector<Value> children);

    const LogicalType& type() const { return type_; }
    bool isNull() const { return null_; }

    template<typename T>
    T get() const {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 16);
        T v;
        std::memcpy(&v, raw_.data(), sizeof(T));
        return v;
    }
    const std::string& str() const { return str_; }
    const std::vector<Value>& children() const { return children_; }

    std::string toString() const;
    // Text a TIMESTAMP value prints as instead of its UTC form: a session time zone only changes how
    // a time is shown (guide/10 TD-10); the value stays the same instant.
    void setDisplayText(std::string text) { str_ = std::move(text); }
    bool operator==(const Value& other) const;
    bool operator!=(const Value& other) const { return !(*this == other); }

private:
    LogicalType type_;
    bool null_ = true;
    std::array<uint8_t, 16> raw_{};
    std::string str_;
    std::vector<Value> children_;
};

} // namespace creekdb
