#pragma once

// Arguments of the ml module's table functions: positional ones first, then `name := value`
// (case-insensitive); positional arguments past the required ones fill the optional names in
// order. Mirrors the graph module's convention for CALL page_rank('G', dampingFactor := 0.85).

#include <algorithm>
#include <cctype>
#include <map>
#include <string>
#include <vector>

#include "creekdb/value.h"
#include "creekdb/exception.h"
#include "processor/table_function.h"

namespace creekdb::ml {

inline std::string upperCase(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

inline bool isInteger(const Value& v) {
    switch (v.type().id()) {
    case TypeID::INT8: case TypeID::INT16: case TypeID::INT32: case TypeID::INT64:
    case TypeID::UINT8: case TypeID::UINT16: case TypeID::UINT32: case TypeID::UINT64: return true;
    default: return false;
    }
}

inline int64_t integerOf(const Value& v, const std::string& what) {
    switch (v.type().id()) {
    case TypeID::INT8: return v.get<int8_t>();
    case TypeID::INT16: return v.get<int16_t>();
    case TypeID::INT32: return v.get<int32_t>();
    case TypeID::INT64: return v.get<int64_t>();
    case TypeID::UINT8: return v.get<uint8_t>();
    case TypeID::UINT16: return v.get<uint16_t>();
    case TypeID::UINT32: return v.get<uint32_t>();
    case TypeID::UINT64: return static_cast<int64_t>(v.get<uint64_t>());
    default: throw BinderException(what + " must be an integer, not " + v.type().toString() + ".");
    }
}

inline double numberOf(const Value& v, const std::string& what) {
    switch (v.type().id()) {
    case TypeID::FLOAT: return v.get<float>();
    case TypeID::DOUBLE: return v.get<double>();
    default:
        if (isInteger(v)) return static_cast<double>(integerOf(v, what));
        throw BinderException(what + " must be a number, not " + v.type().toString() + ".");
    }
}

class Args {
public:
    Args(std::string function, const std::vector<Value>& values, const processor::TableFunctionContext& ctx,
        size_t positional, std::vector<std::string> knownNames)
        : function_(std::move(function)) {
        std::vector<Value> pos;
        for (size_t i = 0; i < values.size(); i++) {
            std::string name = i < ctx.argNames.size() ? upperCase(ctx.argNames[i]) : "";
            if (name.empty()) {
                if (!named_.empty()) throw BinderException(function_ + ": positional arguments must come first.");
                pos.push_back(values[i]);
                continue;
            }
            if (std::find(knownNames.begin(), knownNames.end(), name) == knownNames.end()) {
                throw BinderException(function_ + " has no argument " + ctx.argNames[i] + ".");
            }
            named_[name] = values[i];
        }
        for (size_t i = positional; i < pos.size(); i++) {
            const size_t k = i - positional;
            if (k >= knownNames.size()) throw BinderException(function_ + ": too many arguments.");
            if (named_.count(knownNames[k])) {
                throw BinderException(function_ + ": argument " + knownNames[k] + " given twice.");
            }
            named_[knownNames[k]] = pos[i];
        }
        if (pos.size() < positional) {
            throw BinderException(function_ + " expects " + std::to_string(positional) + " positional arguments.");
        }
        pos.resize(positional);
        positional_ = std::move(pos);
    }

    const Value& at(size_t i) const { return positional_.at(i); }
    std::string string(size_t i, const char* what) const {
        const auto& v = at(i);
        if (v.isNull() || v.type().id() != TypeID::STRING) {
            throw BinderException(function_ + " expects " + what + " (STRING).");
        }
        return v.str();
    }
    const Value* named(const std::string& name) const {
        auto it = named_.find(name);
        return it == named_.end() || it->second.isNull() ? nullptr : &it->second;
    }
    double number(const std::string& name, double fallback) const {
        const auto* v = named(name);
        return v ? numberOf(*v, function_ + ": " + name) : fallback;
    }
    int64_t integer(const std::string& name, int64_t fallback) const {
        const auto* v = named(name);
        return v ? integerOf(*v, function_ + ": " + name) : fallback;
    }
    // An integer option within [lo, hi]. The value is compared as the INT64 it was given as: a number
    // past 32 bits is refused, never cut to the 32 bits a kernel takes.
    int64_t integerIn(const std::string& name, int64_t fallback, int64_t lo, int64_t hi) const {
        const int64_t v = integer(name, fallback);
        if (v < lo || v > hi) {
            std::string option = name;
            std::transform(option.begin(), option.end(), option.begin(), [](unsigned char c) { return std::tolower(c); });
            throw BinderException(function_ + ": " + option + " must be in " + std::to_string(lo) + ".." +
                                  std::to_string(hi) + ", not " + std::to_string(v) + ".");
        }
        return v;
    }
    bool boolean(const std::string& name, bool fallback) const {
        const auto* v = named(name);
        if (!v) return fallback;
        if (v->type().id() != TypeID::BOOL) throw BinderException(function_ + ": " + name + " must be a BOOLEAN.");
        return v->get<bool>();
    }
    std::string text(const std::string& name, const std::string& fallback) const {
        const auto* v = named(name);
        if (!v) return fallback;
        if (v->type().id() != TypeID::STRING) throw BinderException(function_ + ": " + name + " must be a STRING.");
        return v->str();
    }
    const std::string& function() const { return function_; }

private:
    std::string function_;
    std::vector<Value> positional_;
    std::map<std::string, Value> named_;
};

// A LIST / ARRAY of integers.
inline std::vector<int64_t> integerList(const Value& v, const std::string& what) {
    if (v.isNull() || (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY)) {
        throw BinderException(what + " must be a list of integers.");
    }
    std::vector<int64_t> out;
    for (const auto& c : v.children()) {
        if (c.isNull()) throw BinderException(what + " must not contain NULL.");
        out.push_back(integerOf(c, what));
    }
    return out;
}

inline std::vector<std::string> stringList(const Value& v, const std::string& what) {
    std::vector<std::string> out;
    if (!v.isNull() && v.type().id() == TypeID::STRING) return {v.str()};
    if (v.isNull() || (v.type().id() != TypeID::LIST && v.type().id() != TypeID::ARRAY)) {
        throw BinderException(what + " must be a list of strings.");
    }
    for (const auto& c : v.children()) {
        if (c.isNull() || c.type().id() != TypeID::STRING) throw BinderException(what + " must be a list of strings.");
        out.push_back(c.str());
    }
    return out;
}

} // namespace creekdb::ml
