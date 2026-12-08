#include "creekdb/value.h"

#include <charconv>
#include <cmath>

#include "common/datetime.h"
#include "creekdb/exception.h"

namespace creekdb {

Value Value::null(LogicalType type) {
    Value v;
    v.type_ = std::move(type);
    return v;
}

Value::Value(bool v) : Value(fixed(LogicalType{TypeID::BOOL}, static_cast<uint8_t>(v))) {}
Value::Value(int64_t v) : Value(fixed(LogicalType{TypeID::INT64}, v)) {}
Value::Value(double v) : Value(fixed(LogicalType{TypeID::DOUBLE}, v)) {}
Value::Value(std::string v) : Value(text(LogicalType{TypeID::STRING}, std::move(v))) {}
Value::Value(const char* v) : Value(std::string(v)) {}

Value Value::text(LogicalType type, std::string v) {
    Value result;
    result.type_ = std::move(type);
    result.null_ = false;
    result.str_ = std::move(v);
    return result;
}

Value Value::nested(LogicalType type, std::vector<Value> children) {
    Value result;
    result.type_ = std::move(type);
    result.null_ = false;
    result.children_ = std::move(children);
    return result;
}

template<typename T>
static std::string formatFloat(T v) {
    if (std::isnan(v)) {
        return "nan";
    }
    if (std::isinf(v)) {
        return v > 0 ? "inf" : "-inf";
    }
    char buf[64];
    auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    std::string s(buf, end);
    if (s.find_first_of(".e") == std::string::npos) {
        s += ".0";
    }
    return s;
}

static std::string formatDecimal(__int128 unscaled, uint8_t scale) {
    const bool negative = unscaled < 0;
    unsigned __int128 magnitude = negative ? -static_cast<unsigned __int128>(unscaled) : unscaled;
    std::string digits;
    do {
        digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(magnitude % 10)));
        magnitude /= 10;
    } while (magnitude != 0);
    if (scale > 0) {
        if (digits.size() <= scale) {
            digits.insert(0, scale + 1 - digits.size(), '0');
        }
        digits.insert(digits.size() - scale, ".");
    }
    return negative ? "-" + digits : digits;
}

static std::string formatInternalID(int64_t id) {
    return std::to_string(static_cast<uint64_t>(id) >> 48) + ":" +
           std::to_string(static_cast<uint64_t>(id) & ((uint64_t{1} << 48) - 1));
}

std::string Value::toString() const {
    if (null_) {
        return "";
    }
    switch (type_.id()) {
    case TypeID::BOOL: return get<uint8_t>() ? "true" : "false";
    case TypeID::INT8: return std::to_string(get<int8_t>());
    case TypeID::INT16: return std::to_string(get<int16_t>());
    case TypeID::INT32: return std::to_string(get<int32_t>());
    case TypeID::INT64: return std::to_string(get<int64_t>());
    case TypeID::UINT8: return std::to_string(get<uint8_t>());
    case TypeID::UINT16: return std::to_string(get<uint16_t>());
    case TypeID::UINT32: return std::to_string(get<uint32_t>());
    case TypeID::UINT64: return std::to_string(get<uint64_t>());
    case TypeID::FLOAT: return formatFloat(get<float>());
    case TypeID::DOUBLE: return formatFloat(get<double>());
    case TypeID::DECIMAL:
        // Stored unscaled: int64 up to precision 18, __int128 above.
        return formatDecimal(type_.precision() <= 18 ? get<int64_t>() : get<__int128>(),
            type_.scale());
    case TypeID::STRING:
    case TypeID::JSON:
    case TypeID::UUID: return str_;
    case TypeID::BLOB: {
        // Printable ASCII as is, everything else (and backslash) as \xHH, like CAST(blob AS STRING).
        static constexpr char hex[] = "0123456789ABCDEF";
        std::string s;
        for (unsigned char c : str_) {
            if (c >= 32 && c < 127 && c != '\\') {
                s += static_cast<char>(c);
            } else {
                s += "\\x";
                s += hex[c >> 4];
                s += hex[c & 15];
            }
        }
        return s;
    }
    case TypeID::INT128: return formatDecimal(get<__int128>(), 0);
    case TypeID::UINT128: {
        auto v = get<unsigned __int128>();
        std::string digits;
        do {
            digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(v % 10)));
            v /= 10;
        } while (v != 0);
        return digits;
    }
    case TypeID::DATE: return datetime::formatDate(get<int32_t>());
    case TypeID::TIMESTAMP: return !str_.empty() ? str_ : datetime::formatTimestamp(get<int64_t>());
    case TypeID::TIMESTAMP_TZ: return !str_.empty() ? str_ : datetime::formatTimestamp(get<int64_t>()) + "+00";
    case TypeID::TIMESTAMP_SEC:
        return !str_.empty() ? str_ : datetime::formatTimestamp(get<int64_t>() * datetime::MICROS_PER_SECOND);
    case TypeID::TIMESTAMP_MS: return !str_.empty() ? str_ : datetime::formatTimestamp(get<int64_t>() * 1000);
    case TypeID::TIMESTAMP_NS: return !str_.empty() ? str_ : datetime::formatTimestampNanos(get<int64_t>());
    case TypeID::UNION: {
        // children: tag, then one child per member
        auto tag = children_[0].get<uint8_t>();
        return children_[1 + tag].toString();
    }
    case TypeID::INTERNAL_ID: return formatInternalID(get<int64_t>());
    case TypeID::INTERVAL:
        // children: months INT32, days INT32, micros INT64
        return datetime::formatInterval(children_[0].get<int32_t>(), children_[1].get<int32_t>(),
            children_[2].get<int64_t>());
    case TypeID::PERIOD: {
        // children: start TIMESTAMP, end TIMESTAMP (INT64_MAX = unbounded)
        auto end = children_[1].get<int64_t>();
        auto bound = [&](const Value& v) {
            switch (type().pointType()) {
            case TypeID::INT64: return std::to_string(v.get<int64_t>());
            case TypeID::DATE: {
                constexpr int64_t microsPerDay = 86'400'000'000;
                const int64_t us = v.get<int64_t>();
                return datetime::formatDate(static_cast<int32_t>(us / microsPerDay - (us % microsPerDay < 0)));
            }
            default: return v.toString();
            }
        };
        return "[" + bound(children_[0]) + ", " + (end == INT64_MAX ? std::string("inf") : bound(children_[1])) + ")";
    }
    case TypeID::LIST:
    case TypeID::ARRAY: {
        std::string s = "[";
        for (size_t i = 0; i < children_.size(); i++) {
            s += (i ? ", " : "") + children_[i].toString();
        }
        return s + "]";
    }
    case TypeID::MAP: {
        // children: one STRUCT(key, value) per entry
        std::string s = "{";
        for (size_t i = 0; i < children_.size(); i++) {
            s += (i ? ", " : "") + children_[i].children_[0].toString() + "=" +
                 children_[i].children_[1].toString();
        }
        return s + "}";
    }
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        const auto& fields = type_.fields();
        std::string s = "{";
        for (size_t i = 0; i < children_.size(); i++) {
            s += (i ? ", " : "") + fields[i].name + ": " + children_[i].toString();
        }
        return s + "}";
    }
    case TypeID::ANY: return "";
    }
    throw InternalException("Value::toString: unknown type");
}

bool Value::operator==(const Value& other) const {
    auto isTime = [](TypeID id) {
        return id == TypeID::TIMESTAMP || id == TypeID::TIMESTAMP_TZ || id == TypeID::TIMESTAMP_SEC ||
               id == TypeID::TIMESTAMP_MS || id == TypeID::TIMESTAMP_NS;
    };
    return type_ == other.type_ && null_ == other.null_ &&
           (null_ || (raw_ == other.raw_ && (isTime(type_.id()) || str_ == other.str_) &&
                         children_ == other.children_));
}

} // namespace creekdb
