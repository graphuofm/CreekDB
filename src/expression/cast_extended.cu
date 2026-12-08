// Casts of INT128, UINT128, TIMESTAMP_SEC / _MS / _NS / _TZ and UNION (DT-02, DT-10, DT-17).
#include <climits>
//   INT128 is DECIMAL128 with scale 0 on the device: it shares the exact decimal casts.
//   UINT128 is STRUCT(hi UINT64, lo UINT64).
//   Timestamp units are int64 counts of seconds / milliseconds / nanoseconds (TZ: microseconds UTC).
//   UNION is STRUCT(tag UINT8, members...).

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/structs/structs_column_view.hpp>

#include "common/cudf_types.h"
#include "expression/cast.h"
#include "expression/decimal.h"
#include "expression/function_registry.h"
#include "storage/temporal_timezone.h"
#include "storage/text_parse.h"
#include "expression/detail/datetime.cuh"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/strings.cuh"
#include "expression/detail/type_dispatch.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

using u128 = unsigned __int128;
using i128 = __int128;

const LogicalType& int128Proxy() {
    static const LogicalType t = LogicalType::decimal(38, 0);
    return t;
}

[[noreturn]] void unsupportedCast(const LogicalType& from, const LogicalType& to) {
    throw ConversionException("Unsupported casting function from " + from.toString() + " to " +
                              to.toString() + ".");
}

std::string text(cudf::column_view v, const LogicalType& t, int64_t row) {
    return toValue(v, t, static_cast<cudf::size_type>(row)).toString();
}

// ---------------------------------------------------------------------------------------------
// Timestamp units

bool isTimestampType(TypeID id) {
    return id == TypeID::TIMESTAMP || id == TypeID::TIMESTAMP_SEC || id == TypeID::TIMESTAMP_MS ||
           id == TypeID::TIMESTAMP_NS || id == TypeID::TIMESTAMP_TZ;
}

// Nanoseconds per unit of a timestamp type.
int64_t nanosPerUnit(TypeID id) {
    switch (id) {
    case TypeID::TIMESTAMP_SEC: return 1'000'000'000;
    case TypeID::TIMESTAMP_MS: return 1'000'000;
    case TypeID::TIMESTAMP_NS: return 1;
    default: return 1'000; // TIMESTAMP, TIMESTAMP_TZ: microseconds
    }
}

// value * from / to, flooring when dropping precision; false on overflow.
__device__ bool rescaleTime(int64_t v, int64_t from, int64_t to, int64_t& out) {
    if (from >= to) {
        const i128 r = static_cast<i128>(v) * (from / to);
        if (r > INT64_MAX || r < INT64_MIN) {
            return false;
        }
        out = static_cast<int64_t>(r);
        return true;
    }
    out = datetime::floorDiv(v, to / from);
    return true;
}

std::unique_ptr<cudf::column> timeToTime(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    // DATE counts days.
    const int64_t f = from.id() == TypeID::DATE ? int64_t{86'400} * 1'000'000'000 : nanosPerUnit(from.id());
    const int64_t t = to.id() == TypeID::DATE ? int64_t{86'400} * 1'000'000'000 : nanosPerUnit(to.id());
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    std::unique_ptr<cudf::column> result;
    if (from.id() == TypeID::DATE) {
        auto in = kernels::inColumn<int32_t>(v);
        result = kernels::map<int64_t>(toCudfType(to), v.size(), [=] __device__(cudf::size_type i, int64_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            if (!rescaleTime(in[i], f, t, out)) {
                err.raise(i);
                return false;
            }
            return true;
        });
    } else if (to.id() == TypeID::DATE) {
        auto in = kernels::inColumn<int64_t>(v);
        result = kernels::map<int32_t>(toCudfType(to), v.size(), [=] __device__(cudf::size_type i, int32_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            int64_t days;
            rescaleTime(in[i], f, t, days);
            out = static_cast<int32_t>(days);
            return true;
        });
    } else {
        auto in = kernels::inColumn<int64_t>(v);
        result = kernels::map<int64_t>(toCudfType(to), v.size(), [=] __device__(cudf::size_type i, int64_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            if (!rescaleTime(in[i], f, t, out)) {
                err.raise(i);
                return false;
            }
            return true;
        });
    }
    if (auto e = flag.check()) {
        throw OverflowException("Value " + text(v, from, e->row) + " is not within " + to.toString() + " range");
    }
    return result;
}

struct TimeFormatter {
    kernels::In<int64_t> in;
    int64_t unitNanos;
    bool tz;
    __device__ int format(char* out, cudf::size_type i) const {
        const int64_t v = in[i];
        int n;
        if (unitNanos == 1) {
            n = kernels::formatTimestampNanos(out, v);
        } else {
            n = kernels::formatTimestamp(out, v * (unitNanos / 1000));
        }
        if (tz) {
            out[n++] = '+';
            out[n++] = '0';
            out[n++] = '0';
        }
        return n;
    }
    __device__ int length(cudf::size_type i) const {
        if (!in.valid(i)) {
            return -1;
        }
        char buf[64];
        return format(buf, i);
    }
    __device__ void write(cudf::size_type i, char* out) const {
        char buf[64];
        memcpy(out, buf, format(buf, i));
    }
};

std::unique_ptr<cudf::column> formatTimes(cudf::column_view v, const LogicalType& from) {
    return kernels::makeStrings(v.size(),
        TimeFormatter{kernels::inColumn<int64_t>(v), nanosPerUnit(from.id()), from.id() == TypeID::TIMESTAMP_TZ});
}

std::unique_ptr<cudf::column> parseTimes(cudf::column_view v, const LogicalType& to) {
    auto in = kernels::strColumn(v);
    const int64_t unit = nanosPerUnit(to.id());
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<int64_t>(toCudfType(to), v.size(), [=] __device__(cudf::size_type i, int64_t& out) {
        if (!in.valid(i)) {
            return false;
        }
        const auto s = in[i];
        int64_t value;
        // Nanosecond text for TIMESTAMP_NS (its range is smaller), microseconds otherwise.
        const bool nanos = unit == 1;
        if (!kernels::parseTimestamp(s.data(), s.data() + s.size_bytes(), value, nanos) ||
            !rescaleTime(value, nanos ? 1 : 1000, unit, out)) {
            err.raise(i);
            return false;
        }
        return true;
    });
    if (auto e = flag.check()) {
        throw ConversionException("Cast failed. Could not convert \"" + text(v, TypeID::STRING, e->row) +
                                  "\" to " + to.toString() + ".");
    }
    // tstorage hook (TD-10): text without an offset is local to the session zone, as for TIMESTAMP
    // and COPY (W4).
    return storage::applySessionZone(std::move(result), v);
}

// ---------------------------------------------------------------------------------------------
// UINT128

struct U128In {
    kernels::In<int8_t> parent;
    kernels::In<uint64_t> hi, lo;
    __device__ bool valid(cudf::size_type i) const { return parent.valid(i); }
    __device__ u128 operator[](cudf::size_type i) const {
        return (static_cast<u128>(hi[i]) << 64) | lo[i];
    }
};

U128In u128In(cudf::column_view v) {
    U128In in;
    in.parent = kernels::inColumn<int8_t>(v);
    in.parent.data = nullptr;
    cudf::structs_column_view s(v);
    in.hi = kernels::inColumn<uint64_t>(s.get_sliced_child(0, gpu::stream()));
    in.lo = kernels::inColumn<uint64_t>(s.get_sliced_child(1, gpu::stream()));
    return in;
}

// UINT128 column from f(i, u128&) -> valid.
template<typename F>
std::unique_ptr<cudf::column> makeU128(cudf::size_type n, F f) {
    auto hi = cudf::make_numeric_column(cudf::data_type{cudf::type_id::UINT64}, n,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto lo = cudf::make_numeric_column(cudf::data_type{cudf::type_id::UINT64}, n,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto* h = hi->mutable_view().data<uint64_t>();
    auto* l = lo->mutable_view().data<uint64_t>();
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(cudf::size_type i) {
        u128 v = 0;
        const bool valid = f(i, v);
        h[i] = valid ? static_cast<uint64_t>(v >> 64) : 0;
        l[i] = valid ? static_cast<uint64_t>(v) : 0;
        return valid;
    });
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::move(hi));
    children.push_back(std::move(lo));
    return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask), gpu::stream(),
        gpu::memoryResource());
}

template<typename T>
std::unique_ptr<cudf::column> toU128(cudf::column_view v, const LogicalType& from, const LogicalType& to) {
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    std::unique_ptr<cudf::column> result;
    if constexpr (std::is_same_v<T, i128>) {
        auto in = kernels::inColumn<i128>(v);
        result = makeU128(v.size(), [=] __device__(cudf::size_type i, u128& out) {
            if (!in.valid(i)) {
                return false;
            }
            if (in[i] < 0) {
                err.raise(i);
                return false;
            }
            out = static_cast<u128>(in[i]);
            return true;
        });
    } else if constexpr (std::is_floating_point_v<T>) {
        auto in = kernels::inColumn<T>(v);
        result = makeU128(v.size(), [=] __device__(cudf::size_type i, u128& out) {
            if (!in.valid(i)) {
                return false;
            }
            const double r = rint(static_cast<double>(in[i]));
            if (!(r >= 0 && r < 3.4028236692093846e38)) {
                err.raise(i);
                return false;
            }
            out = static_cast<u128>(r);
            return true;
        });
    } else {
        auto in = kernels::inColumn<T>(v);
        result = makeU128(v.size(), [=] __device__(cudf::size_type i, u128& out) {
            const auto error = err;
            if (!in.valid(i)) {
                return false;
            }
            if constexpr (std::is_signed_v<T>) {
                if (in[i] < 0) {
                    error.raise(i);
                    return false;
                }
            }
            out = static_cast<u128>(in[i]);
            return true;
        });
    }
    if (auto e = flag.check()) {
        throw OverflowException("Value " + text(v, from, e->row) + " is not within " + to.toString() + " range");
    }
    return result;
}

template<typename T>
std::unique_ptr<cudf::column> fromU128(cudf::column_view v, const LogicalType& to) {
    auto in = u128In(v);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<T>(toCudfType(to), v.size(), [=] __device__(cudf::size_type i, T& out) {
        const auto error = err;
        if (!in.valid(i)) {
            return false;
        }
        const u128 x = in[i];
        if constexpr (std::is_floating_point_v<T>) {
            out = static_cast<T>(static_cast<double>(x >> 64) * 18446744073709551616.0 +
                                 static_cast<double>(static_cast<uint64_t>(x)));
        } else {
            u128 limit;
            if constexpr (std::is_same_v<T, i128>) {
                limit = (static_cast<u128>(1) << 127) - 1;
            } else {
                limit = static_cast<u128>(std::numeric_limits<T>::max());
            }
            if (x > limit) {
                error.raise(i);
                return false;
            }
            out = static_cast<T>(x);
        }
        return true;
    });
    if (auto e = flag.check()) {
        throw OverflowException("Value " + text(v, TypeID::UINT128, e->row) + " is not within " +
                                to.toString() + " range");
    }
    return result;
}

struct U128Formatter {
    U128In in;
    __device__ int format(char* out, cudf::size_type i) const {
        u128 v = in[i];
        char tmp[48];
        int k = 0;
        do {
            tmp[k++] = static_cast<char>('0' + static_cast<int>(v % 10));
            v /= 10;
        } while (v);
        for (int j = 0; j < k; j++) {
            out[j] = tmp[k - 1 - j];
        }
        return k;
    }
    __device__ int length(cudf::size_type i) const {
        if (!in.valid(i)) {
            return -1;
        }
        char buf[48];
        return format(buf, i);
    }
    __device__ void write(cudf::size_type i, char* out) const {
        char buf[48];
        memcpy(out, buf, format(buf, i));
    }
};

std::unique_ptr<cudf::column> parseU128(cudf::column_view v, const LogicalType& to) {
    auto in = kernels::strColumn(v);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = makeU128(v.size(), [=] __device__(cudf::size_type i, u128& out) {
        if (!in.valid(i)) {
            return false;
        }
        const auto s = in[i];
        const char* b = s.data();
        const char* e = b + s.size_bytes();
        kernels::trim(b, e);
        if (b == e) {
            err.raise(i);
            return false;
        }
        u128 v = 0;
        for (; b < e; b++) {
            if (!kernels::isDigit(*b)) {
                err.raise(i);
                return false;
            }
            const u128 next = v * 10 + static_cast<unsigned>(*b - '0');
            if (v > (~static_cast<u128>(0)) / 10 || next < v * 10) {
                err.raise(i);
                return false;
            }
            v = next;
        }
        out = v;
        return true;
    });
    if (auto e = flag.check()) {
        throw ConversionException("Cast failed. Could not convert \"" + text(v, TypeID::STRING, e->row) +
                                  "\" to " + to.toString() + ".");
    }
    return result;
}

std::unique_ptr<cudf::column> castU128(cudf::column_view v, const LogicalType& from, const LogicalType& to) {
    if (to.id() == TypeID::UINT128) {
        if (from.id() == TypeID::STRING) {
            return parseU128(v, to);
        }
        if (from.id() == TypeID::INT128) {
            return toU128<i128>(v, from, to);
        }
        return dispatchNumeric(from.id(), [&]<typename T>() -> std::unique_ptr<cudf::column> {
            if constexpr (std::is_void_v<T> || std::is_same_v<T, bool>) {
                unsupportedCast(from, to);
            } else {
                return toU128<T>(v, from, to);
            }
        });
    }
    if (to.id() == TypeID::STRING) {
        return kernels::makeStrings(v.size(), U128Formatter{u128In(v)});
    }
    if (to.id() == TypeID::INT128) {
        return fromU128<i128>(v, to);
    }
    return dispatchNumeric(to.id(), [&]<typename T>() -> std::unique_ptr<cudf::column> {
        if constexpr (std::is_void_v<T> || std::is_same_v<T, bool>) {
            unsupportedCast(from, to);
        } else {
            return fromU128<T>(v, to);
        }
    });
}

// ---------------------------------------------------------------------------------------------
// UNION

// The active member as text.
std::unique_ptr<cudf::column> unionToString(cudf::column_view v, const LogicalType& from) {
    cudf::structs_column_view s(v);
    const auto n = v.size();
    auto tags = s.get_sliced_child(0, gpu::stream());
    auto tagIn = kernels::inColumn<uint8_t>(tags);
    std::unique_ptr<cudf::column> result = makeNullColumn(TypeID::STRING, n);
    const auto& members = from.fields();
    for (size_t m = 0; m < members.size(); m++) {
        auto text = castColumn(s.get_sliced_child(static_cast<int>(m + 1), gpu::stream()), *members[m].type,
            TypeID::STRING);
        const auto tag = static_cast<uint8_t>(m);
        auto pick = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
            [=] __device__(cudf::size_type i, bool& out) {
                out = tagIn.valid(i) && tagIn[i] == tag;
                return true;
            });
        result = cudf::copy_if_else(text->view(), result->view(), pick->view(), gpu::stream(),
            gpu::memoryResource());
    }
    mergeNulls(result, {v});
    return result;
}

// STRING -> UNION: each row becomes the first member its text parses as; none: a conversion error.
std::unique_ptr<cudf::column> unionFromText(cudf::column_view v, const LogicalType& to) {
    const auto n = v.size();
    const auto& members = to.fields();
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(nullptr);
    rmm::device_uvector<uint8_t> tags(n, gpu::stream(), gpu::memoryResource());
    constexpr uint8_t NO_TAG = 255;
    thrust::fill(rmm::exec_policy_nosync(gpu::stream()), tags.begin(), tags.end(), NO_TAG);
    auto* tagOut = tags.data();
    auto textIn = kernels::inColumn<int8_t>(v);
    textIn.data = nullptr;
    std::vector<cudf::column_view> parsedViews;
    for (size_t m = 0; m < members.size(); m++) {
        auto parsed = storage::parseText(cudf::strings_column_view(v), *members[m].type);
        auto bad = kernels::inColumn<bool>(parsed.errors->view());
        const auto tag = static_cast<uint8_t>(m);
        kernels::forEach(n, [=] __device__(int64_t i) {
            if (textIn.valid(static_cast<cudf::size_type>(i)) && tagOut[i] == NO_TAG &&
                !(bad.valid(static_cast<cudf::size_type>(i)) && bad[static_cast<cudf::size_type>(i)])) {
                tagOut[i] = tag;
            }
        });
        gpu::stream().sync();
        // Rows where another member won stay NULL in this one.
        auto value = std::move(parsed.column);
        auto keep = kernels::map<bool>(cudf::data_type{cudf::type_id::BOOL8}, n,
            [=] __device__(cudf::size_type i, bool& out) {
                out = tagOut[i] == tag;
                return true;
            });
        auto none = makeNullChild(*members[m].type, n);
        children.push_back(cudf::copy_if_else(value->view(), none->view(), keep->view(), gpu::stream(),
            gpu::memoryResource()));
    }
    // A row no member takes is an error.
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    children[0] = kernels::map<uint8_t>(cudf::data_type{cudf::type_id::UINT8}, n,
        [=] __device__(cudf::size_type i, uint8_t& out) {
            if (!textIn.valid(i)) {
                return false;
            }
            if (tagOut[i] == NO_TAG) {
                err.raise(i);
                return false;
            }
            out = tagOut[i];
            return true;
        });
    if (auto e = flag.check()) {
        throw ConversionException("Could not convert to union type " + to.toString() + ".");
    }
    gpu::stream().sync();
    return cudf::make_structs_column(n, std::move(children), v.null_count(),
        cudf::copy_bitmask(v, gpu::stream(), gpu::memoryResource()), gpu::stream(), gpu::memoryResource());
}

struct TagMap {
    uint8_t target[256];
};

// UNION -> UNION with the source members found by name among the target's.
std::unique_ptr<cudf::column> unionToUnion(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    TagMap map{};
    const auto& src = from.fields();
    const auto& dst = to.fields();
    std::vector<int> sourceOf(dst.size(), -1);
    for (size_t i = 0; i < src.size(); i++) {
        int found = -1;
        for (size_t j = 0; j < dst.size(); j++) {
            if (upperCase(src[i].name) == upperCase(dst[j].name)) {
                found = static_cast<int>(j);
            }
        }
        if (found < 0) {
            unsupportedCast(from, to);
        }
        map.target[i] = static_cast<uint8_t>(found);
        sourceOf[found] = static_cast<int>(i);
    }
    cudf::structs_column_view s(v);
    const auto n = v.size();
    auto tagIn = kernels::inColumn<uint8_t>(s.get_sliced_child(0, gpu::stream()));
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(kernels::map<uint8_t>(cudf::data_type{cudf::type_id::UINT8}, n,
        [=] __device__(cudf::size_type i, uint8_t& out) {
            if (!tagIn.valid(i)) {
                return false;
            }
            out = map.target[tagIn[i]];
            return true;
        }));
    for (size_t j = 0; j < dst.size(); j++) {
        children.push_back(sourceOf[j] < 0
                               ? makeNullChild(*dst[j].type, n)
                               : castColumn(s.get_sliced_child(sourceOf[j] + 1, gpu::stream()),
                                     *src[sourceOf[j]].type, *dst[j].type));
    }
    return cudf::make_structs_column(n, std::move(children), v.null_count(),
        cudf::copy_bitmask(v, gpu::stream(), gpu::memoryResource()), gpu::stream(), gpu::memoryResource());
}

} // namespace

// A UNION column holding `value` (of `valueType`) as member `member` (other members NULL).
std::unique_ptr<cudf::column> makeUnion(cudf::column_view value, const LogicalType& valueType,
    const LogicalType& unionType, size_t member) {
    const auto n = value.size();
    std::vector<std::unique_ptr<cudf::column>> children;
    cudf::numeric_scalar<uint8_t> tag(static_cast<uint8_t>(member), true, gpu::stream());
    children.push_back(cudf::make_column_from_scalar(tag, n, gpu::stream(), gpu::memoryResource()));
    const auto& members = unionType.fields();
    for (size_t m = 0; m < members.size(); m++) {
        children.push_back(m == member ? castColumn(value, valueType, *members[m].type)
                                       : makeNullChild(*members[m].type, n));
    }
    auto mask = cudf::copy_bitmask(value, gpu::stream(), gpu::memoryResource());
    return cudf::make_structs_column(n, std::move(children), value.null_count(), std::move(mask),
        gpu::stream(), gpu::memoryResource());
}

bool isExtendedType(TypeID id) {
    switch (id) {
    case TypeID::INT128:
    case TypeID::UINT128:
    case TypeID::UNION:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ: return true;
    default: return false;
    }
}

std::unique_ptr<cudf::column> castExtended(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    const auto f = from.id();
    const auto t = to.id();
    if (f == TypeID::UINT128 || t == TypeID::UINT128) {
        return castU128(v, from, to);
    }
    if (f == TypeID::UNION) {
        if (t == TypeID::STRING) {
            return unionToString(v, from);
        }
        if (t == TypeID::UNION) {
            return unionToUnion(v, from, to);
        }
        unsupportedCast(from, to);
    }
    if (t == TypeID::UNION) {
        // A value becomes the first member it converts to (its own type first).
        const auto& members = to.fields();
        for (size_t m = 0; m < members.size(); m++) {
            if (*members[m].type == from) {
                return makeUnion(v, from, to, m);
            }
        }
        if (f == TypeID::STRING) {
            return unionFromText(v, to);
        }
        // Then the cheapest implicit conversion; STRING takes anything, so it comes last.
        int best = -1;
        int bestCost = INT_MAX;
        for (size_t m = 0; m < members.size(); m++) {
            if (!implicitlyCastable(from, *members[m].type)) {
                continue;
            }
            const auto id = members[m].type->id();
            const int cost = id == TypeID::STRING ? INT_MAX - 1
                             : members[m].type->isNested() ? 1000
                                                           : implicitCastCost(from, id);
            if (cost < bestCost) {
                bestCost = cost;
                best = static_cast<int>(m);
            }
        }
        if (best >= 0) {
            return makeUnion(v, from, to, static_cast<size_t>(best));
        }
        unsupportedCast(from, to);
    }
    // INT128 shares DECIMAL(38, 0)'s device layout.
    if (f == TypeID::INT128 || t == TypeID::INT128) {
        const auto& from2 = f == TypeID::INT128 ? int128Proxy() : from;
        const auto& to2 = t == TypeID::INT128 ? int128Proxy() : to;
        if (from2.id() == TypeID::BOOL || to2.id() == TypeID::BOOL) {
            unsupportedCast(from, to);
        }
        return castColumn(v, from2, to2);
    }
    // Timestamp units.
    if (t == TypeID::STRING) {
        return formatTimes(v, from);
    }
    if (f == TypeID::STRING) {
        return parseTimes(v, to);
    }
    const bool fromTime = isTimestampType(f) || f == TypeID::DATE;
    const bool toTime = isTimestampType(t) || t == TypeID::DATE;
    if (fromTime && toTime) {
        return timeToTime(v, from, to);
    }
    unsupportedCast(from, to);
}

} // namespace creekdb
