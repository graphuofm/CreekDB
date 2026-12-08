// EXP-14, FN-CST: casts between logical types.

#include "storage/temporal_timezone.h"
#include "expression/cast.h"

#include <cmath>
#include <limits>
#include <type_traits>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/convert/convert_fixed_point.hpp>
#include <cudf/strings/convert/convert_floats.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/strip.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/unary.hpp>

#include "common/cudf_types.h"
#include "expression/decimal.h"
#include "expression/detail/datetime.cuh"
#include "expression/detail/eval_internal.h"
#include "expression/detail/float_format.cuh"
#include "expression/detail/kernels.cuh"
#include "expression/detail/strings.cuh"
#include "expression/detail/type_dispatch.h"
#include "expression/value_conversion.h"
#include "extension/json/json_device.cuh"
#include "extension/json/json_functions.h"
#include "creekdb/exception.h"

namespace creekdb {

namespace {

std::string valueText(cudf::column_view v, const LogicalType& type, int64_t row) {
    return toValue(v, type, static_cast<cudf::size_type>(row)).toString();
}

[[noreturn]] void conversionError(cudf::column_view v, const LogicalType& from,
    const LogicalType& to, int64_t row) {
    throw ConversionException("Cast failed. Could not convert \"" + valueText(v, from, row) +
                              "\" to " + to.toString() + ".");
}

[[noreturn]] void unsupported(const LogicalType& from, const LogicalType& to) {
    throw ConversionException("Unsupported casting function from " + from.toString() + " to " +
                              to.toString() + ".");
}

// ---------------------------------------------------------------------------------------------
// Numeric <-> numeric

template<typename T, typename F>
__device__ bool convertNumber(F x, T& out) {
    if constexpr (std::is_same_v<T, bool>) {
        out = x != 0;
        return true;
    } else if constexpr (std::is_floating_point_v<T>) {
        out = static_cast<T>(x);
        return true;
    } else if constexpr (std::is_same_v<F, bool>) {
        out = static_cast<T>(x ? 1 : 0);
        return true;
    } else if constexpr (std::is_floating_point_v<F>) {
        // Round half to even, as the reference does.
        const double r = rint(static_cast<double>(x));
        constexpr double lo = std::is_signed_v<T>
                                  ? -static_cast<double>(uint64_t{1} << (sizeof(T) * 8 - 1))
                                  : 0.0;
        constexpr double hi = std::is_signed_v<T>
                                  ? static_cast<double>(uint64_t{1} << (sizeof(T) * 8 - 1))
                                  : (sizeof(T) == 8 ? 18446744073709551616.0
                                                    : static_cast<double>(uint64_t{1} << (sizeof(T) * 8)));
        if (!(r >= lo && r < hi)) {
            return false;
        }
        out = static_cast<T>(r);
        return true;
    } else {
        // Integer to integer.
        if constexpr (std::is_signed_v<F> == std::is_signed_v<T>) {
            if (x < std::numeric_limits<T>::min() || x > std::numeric_limits<T>::max()) {
                return false;
            }
        } else if constexpr (std::is_signed_v<F>) {
            if (x < 0 || static_cast<std::make_unsigned_t<F>>(x) > std::numeric_limits<T>::max()) {
                return false;
            }
        } else {
            if (x > static_cast<std::make_unsigned_t<T>>(std::numeric_limits<T>::max())) {
                return false;
            }
        }
        out = static_cast<T>(x);
        return true;
    }
}

template<typename F, typename T>
std::unique_ptr<cudf::column> numericCast(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    auto in = kernels::inColumn<F>(v);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<T>(toCudfType(to), v.size(),
        [=] __device__(cudf::size_type i, T& out) {
            if (!in.valid(i)) {
                return false;
            }
            if (!convertNumber<T, F>(in[i], out)) {
                err.raise(i);
                return false;
            }
            return true;
        });
    if (auto e = flag.check()) {
        throw OverflowException("Value " + valueText(v, from, e->row) + " is not within " +
                                to.toString() + " range");
    }
    return result;
}

bool isNumberOrBool(TypeID id) {
    switch (id) {
#define GG_CASE(ID, T) case TypeID::ID:
        GG_FOR_EACH_NUMERIC(GG_CASE)
#undef GG_CASE
    case TypeID::BOOL:
    case TypeID::DECIMAL: return true;
    default: return false;
    }
}

std::unique_ptr<cudf::column> castNumeric(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    return dispatchNumeric(from.id(), [&]<typename F>() -> std::unique_ptr<cudf::column> {
        if constexpr (std::is_void_v<F>) {
            unsupported(from, to);
        } else {
            return dispatchNumeric(to.id(), [&]<typename T>() -> std::unique_ptr<cudf::column> {
                if constexpr (std::is_void_v<T>) {
                    unsupported(from, to);
                } else {
                    return numericCast<F, T>(v, from, to);
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Temporal

std::unique_ptr<cudf::column> dateToTimestamp(cudf::column_view v, const LogicalType& from) {
    auto in = kernels::inColumn<int32_t>(v);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<int64_t>(toCudfType(TypeID::TIMESTAMP), v.size(),
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            const __int128 r = static_cast<__int128>(in[i]) * kernels::MICROS_PER_DAY;
            if (r > INT64_MAX || r < INT64_MIN) {
                err.raise(i);
                return false;
            }
            out = static_cast<int64_t>(r);
            return true;
        });
    if (auto e = flag.check()) {
        throw OverflowException("Value " + valueText(v, from, e->row) +
                                " is not within TIMESTAMP range");
    }
    return result;
}

std::unique_ptr<cudf::column> timestampToDate(cudf::column_view v) {
    auto in = kernels::inColumn<int64_t>(v);
    return kernels::map<int32_t>(toCudfType(TypeID::DATE), v.size(),
        [=] __device__(cudf::size_type i, int32_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            out = static_cast<int32_t>(datetime::floorDiv(in[i], kernels::MICROS_PER_DAY));
            return true;
        });
}

// ---------------------------------------------------------------------------------------------
// To STRING

template<typename T, int KIND>
struct FixedFormatter {
    kernels::In<T> in;
    __device__ int format(char* out, cudf::size_type i) const {
        const T v = in[i];
        if constexpr (KIND == 0) { // integer
            if constexpr (std::is_signed_v<T>) {
                return kernels::writeInt(out, static_cast<int64_t>(v));
            } else {
                char tmp[24];
                char* s = kernels::writeDigitsBackward(tmp + 24, static_cast<uint64_t>(v));
                int n = static_cast<int>(tmp + 24 - s);
                for (int k = 0; k < n; k++) {
                    out[k] = s[k];
                }
                return n;
            }
        } else if constexpr (KIND == 1) { // bool
            return kernels::writeLiteral(out, v ? "true" : "false");
        } else if constexpr (KIND == 2) { // date
            return kernels::formatDate(out, static_cast<int64_t>(v));
        } else if constexpr (KIND == 3) { // timestamp
            return kernels::formatTimestamp(out, static_cast<int64_t>(v));
        } else if constexpr (KIND == 5) { // FLOAT / DOUBLE, shortest round trip
            if constexpr (std::is_same_v<T, float>) {
                return floatfmt::formatFloat(v, out);
            } else {
                return floatfmt::formatDouble(static_cast<double>(v), out);
            }
        } else { // internal id
            const uint64_t u = static_cast<uint64_t>(v);
            int n = kernels::writeInt(out, static_cast<int64_t>(u >> 48));
            out[n++] = ':';
            n += kernels::writeInt(out + n, static_cast<int64_t>(u & ((uint64_t{1} << 48) - 1)));
            return n;
        }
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
        const int n = format(buf, i);
        memcpy(out, buf, n);
    }
};

template<typename T, int KIND>
std::unique_ptr<cudf::column> formatFixed(cudf::column_view v) {
    return kernels::makeStrings(v.size(), FixedFormatter<T, KIND>{kernels::inColumn<T>(v)});
}

struct IntervalFormatter {
    kernels::In<int8_t> parent;
    kernels::In<int32_t> months, days;
    kernels::In<int64_t> micros;
    __device__ int length(cudf::size_type i) const {
        if (!parent.valid(i)) {
            return -1;
        }
        char buf[128];
        return kernels::formatInterval(buf, months[i], days[i], micros[i]);
    }
    __device__ void write(cudf::size_type i, char* out) const {
        char buf[128];
        const int n = kernels::formatInterval(buf, months[i], days[i], micros[i]);
        memcpy(out, buf, n);
    }
};

std::unique_ptr<cudf::column> formatIntervals(cudf::column_view v) {
    cudf::structs_column_view s(v);
    IntervalFormatter f;
    f.parent = kernels::inColumn<int8_t>(v);
    f.parent.data = nullptr;
    f.months = kernels::inColumn<int32_t>(s.get_sliced_child(0, gpu::stream()));
    f.days = kernels::inColumn<int32_t>(s.get_sliced_child(1, gpu::stream()));
    f.micros = kernels::inColumn<int64_t>(s.get_sliced_child(2, gpu::stream()));
    return kernels::makeStrings(v.size(), f);
}

struct PeriodFormatter {
    kernels::In<int8_t> parent;
    kernels::In<int64_t> start, end;
    TypeID point = TypeID::TIMESTAMP; // how the bounds print (TT-01)
    __device__ int bound(char* out, int64_t v) const {
        if (point == TypeID::INT64) {
            return kernels::writeInt(out, v);
        }
        if (point == TypeID::DATE) {
            constexpr int64_t microsPerDay = 86'400'000'000;
            return kernels::formatDate(out, v / microsPerDay - (v % microsPerDay < 0));
        }
        return kernels::formatTimestamp(out, v);
    }
    __device__ int format(char* out, cudf::size_type i) const {
        int n = 0;
        out[n++] = '[';
        if (start.valid(i)) {
            n += bound(out + n, start[i]);
        }
        out[n++] = ',';
        out[n++] = ' ';
        if (end.valid(i)) {
            if (end[i] == INT64_MAX) {
                n += kernels::writeLiteral(out + n, "inf");
            } else {
                n += bound(out + n, end[i]);
            }
        }
        out[n++] = ')';
        return n;
    }
    __device__ int length(cudf::size_type i) const {
        if (!parent.valid(i)) {
            return -1;
        }
        char buf[96];
        return format(buf, i);
    }
    __device__ void write(cudf::size_type i, char* out) const {
        char buf[96];
        memcpy(out, buf, format(buf, i));
    }
};

std::unique_ptr<cudf::column> formatPeriods(cudf::column_view v, TypeID point) {
    cudf::structs_column_view s(v);
    PeriodFormatter f;
    f.point = point;
    f.parent = kernels::inColumn<int8_t>(v);
    f.parent.data = nullptr;
    f.start = kernels::inColumn<int64_t>(s.get_sliced_child(0, gpu::stream()));
    f.end = kernels::inColumn<int64_t>(s.get_sliced_child(1, gpu::stream()));
    return kernels::makeStrings(v.size(), f);
}

// BLOB bytes: printable ASCII as is, everything else (and backslash) as \xHH.
struct BlobFormatter {
    cudf::column_device_view d;
    __device__ static bool plain(unsigned char c) { return c >= 32 && c < 127 && c != '\\'; }
    __device__ int64_t length(cudf::size_type i) const { // up to 4x the input: 64 bits (M-5)
        if (d.is_null(i)) {
            return -1;
        }
        auto s = d.element<cudf::string_view>(i);
        int64_t n = 0;
        for (int k = 0; k < s.size_bytes(); k++) {
            n += plain(static_cast<unsigned char>(s.data()[k])) ? 1 : 4;
        }
        return n;
    }
    __device__ void write(cudf::size_type i, char* out) const {
        auto s = d.element<cudf::string_view>(i);
        constexpr char hex[] = "0123456789ABCDEF";
        for (int k = 0; k < s.size_bytes(); k++) {
            const auto c = static_cast<unsigned char>(s.data()[k]);
            if (plain(c)) {
                *out++ = static_cast<char>(c);
            } else {
                *out++ = '\\';
                *out++ = 'x';
                *out++ = hex[c >> 4];
                *out++ = hex[c & 15];
            }
        }
    }
};

std::unique_ptr<cudf::column> constantStrings(const std::string& s, cudf::size_type n) {
    return makeConstantColumn(Value(s), TypeID::STRING, n);
}

std::unique_ptr<cudf::column> toStrings(cudf::column_view v, const LogicalType& from);

// "[a, b]" from a LIST column whose elements are formatted with toStrings.
std::unique_ptr<cudf::column> formatList(cudf::column_view v, const LogicalType& from,
    const char* open, const char* close) {
    cudf::lists_column_view lists(v);
    const auto n = v.size();
    if (v.null_count() == n) {
        return makeNullColumn(TypeID::STRING, n); // an all-NULL column need not have offsets
    }
    auto children = lists.get_sliced_child(gpu::stream());
    std::unique_ptr<cudf::column> elements;
    if (from.id() == TypeID::MAP) {
        // entries "key=value"
        cudf::structs_column_view entries(children);
        const auto& entryType = from.childType();
        auto keys = toStrings(entries.get_sliced_child(0, gpu::stream()),
            *entryType.fields()[0].type);
        auto values = toStrings(entries.get_sliced_child(1, gpu::stream()),
            *entryType.fields()[1].type);
        auto eq = constantStrings("=", children.size());
        elements = cudf::strings::concatenate(
            cudf::table_view({keys->view(), eq->view(), values->view()}),
            cudf::string_scalar("", true, gpu::stream()), cudf::string_scalar("", true, gpu::stream()),
            cudf::strings::separator_on_nulls::YES, gpu::stream(), gpu::memoryResource());
        if (children.nullable() && children.null_count() > 0) {
            mergeNulls(elements, {children});
        }
    } else {
        elements = toStrings(children, from.childType());
    }
    // A NULL element prints as nothing but keeps its place: [, 1], [, ].
    elements = cudf::replace_nulls(elements->view(), cudf::string_scalar("", true, gpu::stream()), gpu::stream(),
        gpu::memoryResource());
    // Rebuild the list structure around the formatted elements (offsets rebased to 0).
    auto offsets = cudf::slice(lists.offsets(), {static_cast<cudf::size_type>(v.offset()),
                                                    static_cast<cudf::size_type>(v.offset() + n + 1)},
        gpu::stream())
                       .front();
    auto first = cudf::get_element(offsets, 0, gpu::stream(), gpu::memoryResource());
    auto rebased = cudf::binary_operation(offsets, *first, cudf::binary_operator::SUB,
        offsets.type(), gpu::stream(), gpu::memoryResource());
    auto mask = cudf::copy_bitmask(v, gpu::stream(), gpu::memoryResource());
    auto listOfStrings = cudf::make_lists_column(n, std::move(rebased), std::move(elements),
        v.null_count(), std::move(mask));
    auto joined = cudf::strings::join_list_elements(cudf::lists_column_view(listOfStrings->view()),
        cudf::string_scalar(", ", true, gpu::stream()), cudf::string_scalar("", true, gpu::stream()),
        cudf::strings::separator_on_nulls::YES, cudf::strings::output_if_empty_list::EMPTY_STRING,
        gpu::stream(), gpu::memoryResource());
    auto l = constantStrings(open, n);
    auto r = constantStrings(close, n);
    auto result = cudf::strings::concatenate(cudf::table_view({l->view(), joined->view(), r->view()}),
        cudf::string_scalar("", true, gpu::stream()), cudf::string_scalar("", false, gpu::stream()),
        cudf::strings::separator_on_nulls::YES, gpu::stream(), gpu::memoryResource());
    return result;
}

std::unique_ptr<cudf::column> formatStruct(cudf::column_view v, const LogicalType& from) {
    cudf::structs_column_view s(v);
    const auto n = v.size();
    const auto childTypes = structChildTypes(from);
    std::vector<std::unique_ptr<cudf::column>> pieces;
    for (size_t f = 0; f < childTypes.size(); f++) {
        std::string label = (f == 0 ? "{" : ", ") + from.fields()[f].name + ": ";
        pieces.push_back(constantStrings(label, n));
        pieces.push_back(toStrings(s.get_sliced_child(static_cast<int>(f), gpu::stream()),
            childTypes[f]));
    }
    pieces.push_back(constantStrings(childTypes.empty() ? "{}" : "}", n));
    std::vector<cudf::column_view> views;
    for (const auto& p : pieces) {
        views.push_back(p->view());
    }
    auto result = cudf::strings::concatenate(cudf::table_view(views),
        cudf::string_scalar("", true, gpu::stream()), cudf::string_scalar("", true, gpu::stream()),
        cudf::strings::separator_on_nulls::YES, gpu::stream(), gpu::memoryResource());
    mergeNulls(result, {v});
    return result;
}

std::unique_ptr<cudf::column> toStrings(cudf::column_view v, const LogicalType& from) {
    // Inside nested values too: [to_int128(5)], [union_value(a := 1)].
    if (isExtendedType(from.id())) {
        return castExtended(v, from, TypeID::STRING);
    }
    if (v.type().id() == cudf::type_id::EMPTY || from.id() == TypeID::ANY) {
        return makeNullColumn(TypeID::STRING, v.size());
    }
    switch (from.id()) {
    case TypeID::STRING:
    case TypeID::UUID: return std::make_unique<cudf::column>(v, gpu::stream(), gpu::memoryResource());
    case TypeID::BLOB: {
        auto d = kernels::deviceView(v);
        return kernels::makeStrings(v.size(), BlobFormatter{*d});
    }
    case TypeID::BOOL: return formatFixed<bool, 1>(v);
#define GG_INT_CASE(ID, T)                                                                         \
    case TypeID::ID: return formatFixed<T, 0>(v);
        GG_FOR_EACH_INTEGER(GG_INT_CASE)
#undef GG_INT_CASE
    case TypeID::FLOAT: return formatFixed<float, 5>(v);
    case TypeID::DOUBLE: return formatFixed<double, 5>(v);
    case TypeID::DECIMAL:
        return cudf::strings::from_fixed_point(v, gpu::stream(), gpu::memoryResource());
    case TypeID::DATE: return formatFixed<int32_t, 2>(v);
    case TypeID::TIMESTAMP: return formatFixed<int64_t, 3>(v);
    case TypeID::INTERNAL_ID: return formatFixed<int64_t, 4>(v);
    case TypeID::INTERVAL: return formatIntervals(v);
    case TypeID::PERIOD: return formatPeriods(v, from.pointType());
    case TypeID::LIST:
    case TypeID::ARRAY: return formatList(v, from, "[", "]");
    case TypeID::MAP: return formatList(v, from, "{", "}");
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: return formatStruct(v, from);
    default: break;
    }
    unsupported(from, TypeID::STRING);
}

// ---------------------------------------------------------------------------------------------
// From STRING

template<typename T>
__device__ bool parseInteger(const char* b, const char* e, T& out) {
    kernels::trim(b, e);
    bool negative = false;
    if (b < e && *b == '-') {
        negative = true;
        b++;
    }
    if (b == e) {
        return false;
    }
    unsigned __int128 mag = 0;
    for (; b < e; b++) {
        if (!kernels::isDigit(*b)) {
            return false;
        }
        mag = mag * 10 + static_cast<unsigned>(*b - '0');
        if (mag > (static_cast<unsigned __int128>(1) << 64)) {
            return false;
        }
    }
    __int128 v = negative ? -static_cast<__int128>(mag) : static_cast<__int128>(mag);
    if (v < static_cast<__int128>(std::numeric_limits<T>::min()) ||
        v > static_cast<__int128>(std::numeric_limits<T>::max())) {
        return false;
    }
    out = static_cast<T>(v);
    return true;
}

__device__ bool parseBool(const char* b, const char* e, bool& out) {
    kernels::trim(b, e);
    if (kernels::equalsLower(b, e, "true") || kernels::equalsLower(b, e, "t") ||
        kernels::equalsLower(b, e, "1")) {
        out = true;
        return true;
    }
    if (kernels::equalsLower(b, e, "false") || kernels::equalsLower(b, e, "f") ||
        kernels::equalsLower(b, e, "0")) {
        out = false;
        return true;
    }
    return false;
}

template<typename T, int KIND>
std::unique_ptr<cudf::column> parseFixed(cudf::column_view v, const LogicalType& to) {
    auto dv = kernels::deviceView(v);
    auto d = *dv;
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<T>(toCudfType(to), v.size(),
        [=] __device__(cudf::size_type i, T& out) {
            if (d.is_null(i)) {
                return false;
            }
            auto s = d.element<cudf::string_view>(i);
            const char* b = s.data();
            const char* e = b + s.size_bytes();
            bool ok;
            if constexpr (KIND == 0) {
                ok = parseInteger<T>(b, e, out);
            } else if constexpr (KIND == 1) {
                ok = parseBool(b, e, out);
            } else if constexpr (KIND == 2) {
                ok = kernels::parseDate(b, e, out);
            } else {
                ok = kernels::parseTimestamp(b, e, out);
            }
            if (!ok) {
                err.raise(i);
                return false;
            }
            return true;
        });
    if (auto e = flag.check()) {
        conversionError(v, TypeID::STRING, to, e->row);
    }
    return result;
}

std::unique_ptr<cudf::column> parseIntervals(cudf::column_view v, const LogicalType& to) {
    auto dv = kernels::deviceView(v);
    auto d = *dv;
    const auto n = v.size();
    auto months = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32}, n,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto days = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32}, n,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    auto micros = cudf::make_fixed_width_column(
        cudf::data_type{cudf::type_id::DURATION_MICROSECONDS}, n, cudf::mask_state::UNALLOCATED,
        gpu::stream(), gpu::memoryResource());
    auto* m = months->mutable_view().data<int32_t>();
    auto* dd = days->mutable_view().data<int32_t>();
    auto* u = micros->mutable_view().data<int64_t>();
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto [mask, nulls] = kernels::makeValidity(n, [=] __device__(cudf::size_type i) {
        m[i] = 0;
        dd[i] = 0;
        u[i] = 0;
        if (d.is_null(i)) {
            return false;
        }
        auto s = d.element<cudf::string_view>(i);
        kernels::IntervalParts parts;
        if (!kernels::parseInterval(s.data(), s.data() + s.size_bytes(), parts)) {
            err.raise(i);
            return false;
        }
        m[i] = parts.months;
        dd[i] = parts.days;
        u[i] = parts.micros;
        return true;
    });
    if (auto e = flag.check()) {
        conversionError(v, TypeID::STRING, to, e->row);
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(std::move(months));
    children.push_back(std::move(days));
    children.push_back(std::move(micros));
    return cudf::make_structs_column(n, std::move(children), nulls, std::move(mask), gpu::stream(),
        gpu::memoryResource());
}

__device__ int hexValue(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

// UUID text: 32 hex digits, optionally hyphenated and in braces; output canonical lower case.
struct UuidParser {
    cudf::column_device_view d;
    kernels::ErrorRef err;
    __device__ bool digits(cudf::size_type i, uint8_t* out) const {
        auto s = d.element<cudf::string_view>(i);
        const char* b = s.data();
        const char* e = b + s.size_bytes();
        kernels::trim(b, e);
        if (b < e && *b == '{') {
            if (e[-1] != '}') {
                return false;
            }
            b++;
            e--;
        }
        int n = 0;
        for (; b < e; b++) {
            if (*b == '-') {
                continue;
            }
            const int h = hexValue(*b);
            if (h < 0 || n >= 32) {
                return false;
            }
            out[n++] = static_cast<uint8_t>(h);
        }
        return n == 32;
    }
    __device__ int length(cudf::size_type i) const {
        if (d.is_null(i)) {
            return -1;
        }
        uint8_t h[32];
        if (!digits(i, h)) {
            err.raise(i);
            return -1;
        }
        return 36;
    }
    __device__ void write(cudf::size_type i, char* out) const {
        uint8_t h[32];
        digits(i, h);
        constexpr char hex[] = "0123456789abcdef";
        int k = 0;
        for (int j = 0; j < 32; j++) {
            if (j == 8 || j == 12 || j == 16 || j == 20) {
                out[k++] = '-';
            }
            out[k++] = hex[h[j]];
        }
    }
};

// BLOB text: "\xHH" escapes become bytes, everything else is copied.
struct BlobParser {
    cudf::column_device_view d;
    kernels::ErrorRef err;
    __device__ int decode(cudf::size_type i, char* out) const {
        auto s = d.element<cudf::string_view>(i);
        const char* p = s.data();
        const char* e = p + s.size_bytes();
        int n = 0;
        while (p < e) {
            if (*p == '\\') {
                if (e - p < 4 || (p[1] != 'x' && p[1] != 'X') || hexValue(p[2]) < 0 ||
                    hexValue(p[3]) < 0) {
                    return -1;
                }
                if (out) {
                    out[n] = static_cast<char>(hexValue(p[2]) * 16 + hexValue(p[3]));
                }
                p += 4;
            } else {
                // Bytes that are not ASCII must be written as \xHH: the text encoding is not the blob.
                if (static_cast<unsigned char>(*p) >= 0x80) {
                    return -1;
                }
                if (out) {
                    out[n] = *p;
                }
                p++;
            }
            n++;
        }
        return n;
    }
    __device__ int length(cudf::size_type i) const {
        if (d.is_null(i)) {
            return -1;
        }
        const int n = decode(i, nullptr);
        if (n < 0) {
            err.raise(i);
        }
        return n;
    }
    __device__ void write(cudf::size_type i, char* out) const { decode(i, out); }
};

std::unique_ptr<cudf::column> parseFloats(cudf::column_view v, const LogicalType& to) {
    auto stripped = cudf::strings::strip(cudf::strings_column_view(v),
        cudf::strings::side_type::BOTH, cudf::string_scalar("", true, gpu::stream()), gpu::stream(),
        gpu::memoryResource());
    auto ok = cudf::strings::is_float(cudf::strings_column_view(stripped->view()), gpu::stream(),
        gpu::memoryResource());
    auto okView = ok->view();
    auto okIn = kernels::inColumn<bool>(okView);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    kernels::forEach(v.size(), [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        if (okIn.valid(row) && !okIn[row]) {
            err.raise(i);
        }
    });
    if (auto e = flag.check()) {
        conversionError(v, TypeID::STRING, to, e->row);
    }
    return cudf::strings::to_floats(cudf::strings_column_view(stripped->view()), toCudfType(to),
        gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> fromStrings(cudf::column_view v, const LogicalType& to) {
    switch (to.id()) {
    case TypeID::STRING: return std::make_unique<cudf::column>(v, gpu::stream(), gpu::memoryResource());
    case TypeID::BOOL: return parseFixed<bool, 1>(v, to);
#define GG_INT_CASE(ID, T)                                                                         \
    case TypeID::ID: return parseFixed<T, 0>(v, to);
        GG_FOR_EACH_INTEGER(GG_INT_CASE)
#undef GG_INT_CASE
    case TypeID::FLOAT:
    case TypeID::DOUBLE: return parseFloats(v, to);
    case TypeID::DATE: return parseFixed<int32_t, 2>(v, to);
    case TypeID::TIMESTAMP: return storage::applySessionZone(parseFixed<int64_t, 3>(v, to), v); // tstorage hook (TD-10)
    case TypeID::INTERVAL: return parseIntervals(v, to);
    case TypeID::UUID: {
        auto d = kernels::deviceView(v);
        kernels::ErrorFlag flag;
        auto result = kernels::makeStrings(v.size(), UuidParser{*d, flag.ref()});
        if (auto e = flag.check()) {
            conversionError(v, TypeID::STRING, to, e->row);
        }
        return result;
    }
    case TypeID::BLOB: {
        auto d = kernels::deviceView(v);
        kernels::ErrorFlag flag;
        auto result = kernels::makeStrings(v.size(), BlobParser{*d, flag.ref()});
        if (auto e = flag.check()) {
            conversionError(v, TypeID::STRING, to, e->row);
        }
        return result;
    }
    case TypeID::DECIMAL: {
        auto stripped = cudf::strings::strip(cudf::strings_column_view(v),
            cudf::strings::side_type::BOTH, cudf::string_scalar("", true, gpu::stream()),
            gpu::stream(), gpu::memoryResource());
        auto ok = cudf::strings::is_fixed_point(cudf::strings_column_view(stripped->view()),
            toCudfType(to), gpu::stream(), gpu::memoryResource());
        auto okIn = kernels::inColumn<bool>(ok->view());
        kernels::ErrorFlag flag;
        auto err = flag.ref();
        kernels::forEach(v.size(), [=] __device__(int64_t i) {
            const auto row = static_cast<cudf::size_type>(i);
            if (okIn.valid(row) && !okIn[row]) {
                err.raise(i);
            }
        });
        if (auto e = flag.check()) {
            conversionError(v, TypeID::STRING, to, e->row);
        }
        return cudf::strings::to_fixed_point(cudf::strings_column_view(stripped->view()),
            toCudfType(to), gpu::stream(), gpu::memoryResource());
    }
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP:
    case TypeID::STRUCT: return parseNested(v, to);
    default: break;
    }
    throw NotImplementedException("Casting STRING to " + to.toString() + " is not supported yet.");
}

// ---------------------------------------------------------------------------------------------
// Nested

std::unique_ptr<cudf::column> castList(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    cudf::lists_column_view lists(v);
    const auto n = v.size();
    auto children = lists.get_sliced_child(gpu::stream());
    auto elements = castColumn(children, from.childType(), to.childType());
    auto offsets = cudf::slice(lists.offsets(), {static_cast<cudf::size_type>(v.offset()),
                                                    static_cast<cudf::size_type>(v.offset() + n + 1)},
        gpu::stream())
                       .front();
    auto first = cudf::get_element(offsets, 0, gpu::stream(), gpu::memoryResource());
    auto rebased = cudf::binary_operation(offsets, *first, cudf::binary_operator::SUB,
        offsets.type(), gpu::stream(), gpu::memoryResource());
    if (to.id() == TypeID::ARRAY && from.id() != TypeID::ARRAY) {
        // Every non-NULL list must have the array's size.
        const auto size = static_cast<int32_t>(to.arraySize());
        auto o = rebased->view().data<int32_t>();
        auto parent = kernels::inColumn<int8_t>(v);
        parent.data = nullptr;
        kernels::ErrorFlag flag;
        auto err = flag.ref();
        kernels::forEach(n, [=] __device__(int64_t i) {
            const auto row = static_cast<cudf::size_type>(i);
            if (parent.valid(row) && o[i + 1] - o[i] != size) {
                err.raise(i);
            }
        });
        if (auto e = flag.check()) {
            throw ConversionException("Cast failed. " + valueText(v, from, e->row) +
                                      " does not have " + std::to_string(size) + " elements.");
        }
    }
    return cudf::make_lists_column(n, std::move(rebased), std::move(elements), v.null_count(),
        cudf::copy_bitmask(v, gpu::stream(), gpu::memoryResource()));
}

std::unique_ptr<cudf::column> castStruct(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    cudf::structs_column_view s(v);
    auto fromTypes = structChildTypes(from);
    auto toTypes = structChildTypes(to);
    std::vector<std::unique_ptr<cudf::column>> children;
    for (size_t f = 0; f < toTypes.size(); f++) {
        children.push_back(
            castColumn(s.get_sliced_child(static_cast<int>(f), gpu::stream()), fromTypes[f], toTypes[f]));
    }
    return cudf::make_structs_column(v.size(), std::move(children), v.null_count(),
        cudf::copy_bitmask(v, gpu::stream(), gpu::memoryResource()), gpu::stream(),
        gpu::memoryResource());
}

// ---------------------------------------------------------------------------------------------
// JSON (DT-20): a document is its text as written. Text is validated on the way in; other values
// are serialized; a document converts to other types through its text.

std::unique_ptr<cudf::column> castJson(cudf::column_view v, const LogicalType& from, const LogicalType& to) {
    if (from.id() == TypeID::JSON) {
        return castColumn(v, LogicalType(TypeID::STRING), to);
    }
    if (from.id() != TypeID::STRING) {
        return json::toJsonColumn(v, from);
    }
    auto d = kernels::deviceView(v);
    const auto dv = *d;
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    kernels::forEach(v.size(), [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        if (dv.is_null(row)) {
            return;
        }
        const auto s = dv.element<cudf::string_view>(row);
        const char* vb;
        const char* ve;
        if (!json::parseDocument(s.data(), s.data() + s.size_bytes(), vb, ve)) {
            err.raise(i);
        }
    });
    if (auto e = flag.check()) {
        throw ConversionException("Cannot convert " + valueText(v, from, e->row) + " to JSON.");
    }
    return std::make_unique<cudf::column>(v, gpu::stream(), gpu::memoryResource());
}

} // namespace

std::unique_ptr<cudf::column> castColumn(cudf::column_view v, const LogicalType& from,
    const LogicalType& to) {
    if (from == to) {
        return std::make_unique<cudf::column>(v, gpu::stream(), gpu::memoryResource());
    }
    if (from.id() == TypeID::ANY || v.type().id() == cudf::type_id::EMPTY) {
        return makeNullColumn(to, v.size());
    }
    if (from.id() == TypeID::JSON || to.id() == TypeID::JSON) {
        return castJson(v, from, to);
    }
    if (isExtendedType(from.id()) || isExtendedType(to.id())) {
        return castExtended(v, from, to);
    }
    if (to.id() == TypeID::STRING) {
        return toStrings(v, from);
    }
    if (from.id() == TypeID::STRING) {
        return fromStrings(v, to);
    }
    const auto f = from.id();
    const auto t = to.id();
    if (isNumberOrBool(f) && isNumberOrBool(t) && f != TypeID::DECIMAL && t != TypeID::DECIMAL) {
        if (t == TypeID::BOOL && f != TypeID::BOOL) {
            unsupported(from, to);
        }
        return castNumeric(v, from, to);
    }
    if (f == TypeID::DECIMAL || t == TypeID::DECIMAL) {
        if (from.isNumeric() && to.isNumeric()) {
            return castDecimal(v, from, to);
        }
        unsupported(from, to);
    }
    if (f == TypeID::DATE && t == TypeID::TIMESTAMP) {
        return dateToTimestamp(v, from);
    }
    if (f == TypeID::TIMESTAMP && t == TypeID::DATE) {
        return timestampToDate(v);
    }
    if (f == TypeID::INTERNAL_ID && t == TypeID::INT64) {
        return std::make_unique<cudf::column>(v, gpu::stream(), gpu::memoryResource());
    }
    if (f == TypeID::UUID && t == TypeID::BLOB) {
        unsupported(from, to);
    }
    const bool fromList = f == TypeID::LIST || f == TypeID::ARRAY;
    const bool toList = t == TypeID::LIST || t == TypeID::ARRAY;
    if ((fromList && toList) || (f == TypeID::MAP && t == TypeID::MAP)) {
        return castList(v, from, to);
    }
    if (f == TypeID::STRUCT && t == TypeID::STRUCT) {
        return castStruct(v, from, to);
    }
    unsupported(from, to);
}

} // namespace creekdb
