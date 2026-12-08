#pragma once

// User-defined scalar functions (guide/07 FN-UDF). A function belongs to one Database and is called
// from Cypher like any built-in function. Connection::createScalarFunction and friends register it.
//
// C++ and Python functions run on the host: arguments are copied from the device at the operator
// boundary, the result is copied back, and the query is recorded in the issue ledger as a CPU
// fallback. CUDA functions (Connection::createCudaFunction) run on the GPU: their source is compiled
// by NVRTC and inlined into the expression's kernel.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "creekdb/exception.h"
#include "creekdb/types.h"
#include "creekdb/value.h"

namespace creekdb {

struct UdfOptions {
    // The function sees NULL arguments. Otherwise a row with a NULL argument gives NULL and scalar
    // functions are not called for it.
    bool callOnNull = false;
    // Same arguments, same result: calls with constant arguments are folded when the plan is built.
    bool deterministic = false;
};

// One column of a batch of rows in host memory, as a vectorized function sees it. Fixed-width types
// (BOOL, integers, FLOAT, DOUBLE, DATE, TIMESTAMP*, INTERNAL_ID) are a C array of the physical type
// (BOOL: one byte, 0 or 1); read other types with getValue / getString.
class UdfVector {
public:
    UdfVector(LogicalType type, uint64_t size);

    const LogicalType& type() const { return type_; }
    uint64_t size() const { return size_; }
    bool isFixedWidth() const { return width_ > 0; }
    // Bytes per value; 0 unless fixed-width.
    uint32_t width() const { return width_; }

    bool isNull(uint64_t row) const { return valid_[row] == 0; }
    void setNull(uint64_t row, bool isNull = true) { valid_[row] = isNull ? 0 : 1; }

    template<typename T>
    const T* data() const {
        checkWidth(sizeof(T));
        return reinterpret_cast<const T*>(bytes_.data());
    }
    template<typename T>
    T* data() {
        checkWidth(sizeof(T));
        return reinterpret_cast<T*>(bytes_.data());
    }

    // Any type. setValue also clears or sets the NULL flag and converts numbers to the column's
    // type; other values must have the column's type.
    Value getValue(uint64_t row) const;
    void setValue(uint64_t row, const Value& value);
    // STRING, BLOB, UUID.
    const std::string& getString(uint64_t row) const { return values_[row].str(); }
    void setString(uint64_t row, std::string text);

    // Internal: raw storage for the device transfer.
    uint8_t* bytes() { return bytes_.data(); }
    const uint8_t* bytes() const { return bytes_.data(); }
    std::vector<uint8_t>& validity() { return valid_; }
    const std::vector<uint8_t>& validity() const { return valid_; }
    std::vector<Value>& values() { return values_; }
    const std::vector<Value>& values() const { return values_; }

private:
    void checkWidth(size_t size) const {
        if (size != width_) {
            throw BinderException("UdfVector of " + type_.toString() + " accessed as a C++ type of " +
                                  std::to_string(size) + " bytes.");
        }
    }

    LogicalType type_;
    uint64_t size_;
    uint32_t width_;
    std::vector<uint8_t> bytes_;
    std::vector<uint8_t> valid_;
    std::vector<Value> values_;
};

// Fills `result` (one row per argument row) from `args`.
using VectorizedUdf = std::function<void(const std::vector<UdfVector>& args, UdfVector& result)>;
// One row at a time with boxed values.
using ValueUdf = std::function<Value(const std::vector<Value>& args)>;

namespace detail {

// Logical type of a C++ type used in a scalar function's signature.
template<typename T, typename = void>
struct UdfTypeOf;
template<>
struct UdfTypeOf<bool> {
    static TypeID id() { return TypeID::BOOL; }
};
template<typename T>
struct UdfTypeOf<T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>> {
    static TypeID id() {
        constexpr bool s = std::is_signed_v<T>;
        switch (sizeof(T)) {
        case 1: return s ? TypeID::INT8 : TypeID::UINT8;
        case 2: return s ? TypeID::INT16 : TypeID::UINT16;
        case 4: return s ? TypeID::INT32 : TypeID::UINT32;
        default: return s ? TypeID::INT64 : TypeID::UINT64;
        }
    }
};
template<>
struct UdfTypeOf<float> {
    static TypeID id() { return TypeID::FLOAT; }
};
template<>
struct UdfTypeOf<double> {
    static TypeID id() { return TypeID::DOUBLE; }
};
template<>
struct UdfTypeOf<std::string> {
    static TypeID id() { return TypeID::STRING; }
};
template<>
struct UdfTypeOf<std::string_view> {
    static TypeID id() { return TypeID::STRING; }
};

template<typename T>
using UdfBare = std::remove_cv_t<std::remove_reference_t<T>>;

// Reads and writes of one row through the C++ type.
template<typename T>
inline constexpr bool isUdfText = std::is_same_v<T, std::string> || std::is_same_v<T, std::string_view>;

template<typename T>
T udfRead(const UdfVector& v, uint64_t row) {
    if constexpr (isUdfText<T>) {
        return T(v.getString(row));
    } else if constexpr (std::is_same_v<T, bool>) {
        return v.data<uint8_t>()[row] != 0;
    } else {
        return v.data<T>()[row];
    }
}

template<typename T>
void udfWrite(UdfVector& v, uint64_t row, T value) {
    if constexpr (isUdfText<T>) {
        v.setString(row, std::string(value));
    } else if constexpr (std::is_same_v<T, bool>) {
        v.data<uint8_t>()[row] = value ? 1 : 0;
    } else {
        v.data<T>()[row] = value;
    }
}

// R(A...) of a function pointer or a non-generic callable object.
template<typename F>
struct UdfSignature : UdfSignature<decltype(&F::operator())> {};
template<typename R, typename... A>
struct UdfSignature<R (*)(A...)> {
    using Result = UdfBare<R>;
    using Args = std::tuple<UdfBare<A>...>;
};
template<typename C, typename R, typename... A>
struct UdfSignature<R (C::*)(A...) const> : UdfSignature<R (*)(A...)> {};
template<typename C, typename R, typename... A>
struct UdfSignature<R (C::*)(A...)> : UdfSignature<R (*)(A...)> {};

template<typename R, typename... A, typename F, size_t... I>
VectorizedUdf udfTyped(F f, bool callOnNull, std::index_sequence<I...>) {
    return [f = std::move(f), callOnNull](const std::vector<UdfVector>& args, UdfVector& result) mutable {
        const uint64_t n = result.size();
        for (uint64_t row = 0; row < n; row++) {
            if (!callOnNull && (args[I].isNull(row) || ...)) {
                result.setNull(row);
                continue;
            }
            udfWrite<R>(result, row, f(udfRead<A>(args[I], row)...));
        }
    };
}

template<typename F, typename R, typename Tuple>
struct UdfTypedFactory;
template<typename F, typename R, typename... A>
struct UdfTypedFactory<F, R, std::tuple<A...>> {
    static VectorizedUdf make(F f, bool callOnNull) {
        return udfTyped<R, A...>(std::move(f), callOnNull, std::index_sequence_for<A...>{});
    }
    static std::vector<LogicalType> params() { return {LogicalType(UdfTypeOf<A>::id())...}; }
};

} // namespace detail

} // namespace creekdb
