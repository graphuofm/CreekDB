#include "extension/json/json_host.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <map>

namespace creekdb::json {

namespace {

struct Parser {
    std::string_view s;
    size_t i = 0;
    int depth = 0;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) {
            ++i;
        }
    }
    bool literal(const char* lit) {
        const size_t n = std::strlen(lit);
        if (s.substr(i, n) != lit) {
            return false;
        }
        i += n;
        return true;
    }
    static void utf8(uint32_t cp, std::string& out) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    bool hex4(uint32_t& v) {
        if (i + 4 > s.size()) {
            return false;
        }
        v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s[i + k];
            const int h = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
                        : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (h < 0) {
                return false;
            }
            v = v * 16 + static_cast<uint32_t>(h);
        }
        i += 4;
        return true;
    }
    bool string(std::string& out) {
        ++i; // "
        while (i < s.size()) {
            const auto c = static_cast<unsigned char>(s[i]);
            if (c == '"') {
                ++i;
                return true;
            }
            if (c < 0x20) {
                return false;
            }
            if (c != '\\') {
                out += static_cast<char>(c);
                ++i;
                continue;
            }
            if (++i >= s.size()) {
                return false;
            }
            const char x = s[i++];
            switch (x) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t cp;
                if (!hex4(cp)) {
                    return false;
                }
                if (cp >= 0xD800 && cp < 0xDC00 && s.substr(i, 2) == "\\u") {
                    const size_t save = i;
                    i += 2;
                    uint32_t low;
                    if (hex4(low) && low >= 0xDC00 && low < 0xE000) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    } else {
                        i = save;
                    }
                }
                utf8(cp, out);
                break;
            }
            default: return false;
            }
        }
        return false;
    }
    bool number(Node& n) {
        const size_t start = i;
        if (i < s.size() && s[i] == '-') {
            ++i;
        }
        auto digit = [&] { return i < s.size() && s[i] >= '0' && s[i] <= '9'; };
        if (!digit()) {
            return false;
        }
        if (s[i] == '0') {
            ++i;
        } else {
            while (digit()) {
                ++i;
            }
        }
        bool integral = true;
        if (i < s.size() && s[i] == '.') {
            integral = false;
            ++i;
            if (!digit()) {
                return false;
            }
            while (digit()) {
                ++i;
            }
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            integral = false;
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) {
                ++i;
            }
            if (!digit()) {
                return false;
            }
            while (digit()) {
                ++i;
            }
        }
        const std::string_view token = s.substr(start, i - start);
        if (integral) {
            if (token[0] == '-') {
                int64_t v;
                const auto r = std::from_chars(token.data(), token.data() + token.size(), v);
                if (r.ec == std::errc() && r.ptr == token.data() + token.size()) {
                    n.kind = v == 0 ? Node::Kind::UNSIGNED : Node::Kind::INTEGER;
                    n.integer = v;
                    n.unsignedValue = 0;
                    return true;
                }
            } else {
                uint64_t v;
                const auto r = std::from_chars(token.data(), token.data() + token.size(), v);
                if (r.ec == std::errc() && r.ptr == token.data() + token.size()) {
                    n.kind = Node::Kind::UNSIGNED;
                    n.unsignedValue = v;
                    return true;
                }
            }
        }
        n.kind = Node::Kind::DOUBLE;
        n.number = std::strtod(std::string(token).c_str(), nullptr);
        return true;
    }
    bool value(Node& n) {
        ws();
        if (i >= s.size() || ++depth > 1024) {
            return false;
        }
        bool ok = true;
        switch (s[i]) {
        case '{': {
            n.kind = Node::Kind::OBJECT;
            ++i;
            ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                break;
            }
            while (true) {
                ws();
                std::string key;
                if (i >= s.size() || s[i] != '"' || !string(key)) {
                    return false;
                }
                ws();
                if (i >= s.size() || s[i] != ':') {
                    return false;
                }
                ++i;
                Node child;
                if (!value(child)) {
                    return false;
                }
                n.members.emplace_back(std::move(key), std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    break;
                }
                return false;
            }
            break;
        }
        case '[': {
            n.kind = Node::Kind::ARRAY;
            ++i;
            ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                break;
            }
            while (true) {
                Node child;
                if (!value(child)) {
                    return false;
                }
                n.elements.push_back(std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']') {
                    ++i;
                    break;
                }
                return false;
            }
            break;
        }
        case '"':
            n.kind = Node::Kind::STRING;
            ok = string(n.text);
            break;
        case 't':
            n.kind = Node::Kind::BOOLEAN;
            n.boolean = true;
            ok = literal("true");
            break;
        case 'f':
            n.kind = Node::Kind::BOOLEAN;
            ok = literal("false");
            break;
        case 'n':
            n.kind = Node::Kind::NULL_VALUE;
            ok = literal("null");
            break;
        default: ok = number(n);
        }
        --depth;
        return ok;
    }
};

void writeString(const std::string& s, std::string& out) {
    out += '"';
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out += ch;
            }
        }
    }
    out += '"';
}

// The reference's double text (see json_device.cuh formatDouble).
void writeDouble(double v, std::string& out) {
    if (!std::isfinite(v)) {
        out += "null";
        return;
    }
    if (v == 0) {
        out += std::signbit(v) ? "-0.0" : "0.0";
        return;
    }
    char sci[64];
    const auto r = std::to_chars(sci, sci + sizeof(sci), v, std::chars_format::scientific);
    std::string t(sci, r.ptr);
    // t = [-]d[.ddd]e(+|-)xx
    const bool negative = t[0] == '-';
    if (negative) {
        t.erase(0, 1);
    }
    const size_t epos = t.find('e');
    const int x = std::stoi(t.substr(epos + 1));
    std::string digits = t.substr(0, epos);
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    const int n = static_cast<int>(digits.size());
    const int k = x + 1;
    if (negative) {
        out += '-';
    }
    if (x > -7 && x < 21) {
        if (k <= 0) {
            out += "0." + std::string(static_cast<size_t>(-k), '0') + digits;
        } else if (k < n) {
            out += digits.substr(0, static_cast<size_t>(k)) + "." + digits.substr(static_cast<size_t>(k));
        } else {
            out += digits + std::string(static_cast<size_t>(k - n), '0') + ".0";
        }
        return;
    }
    out += digits.substr(0, 1);
    if (n > 1) {
        out += "." + digits.substr(1);
    }
    out += "e" + std::to_string(x);
}

void writeNode(const Node& n, std::string& out) {
    switch (n.kind) {
    case Node::Kind::NULL_VALUE: out += "null"; break;
    case Node::Kind::BOOLEAN: out += n.boolean ? "true" : "false"; break;
    case Node::Kind::INTEGER: out += std::to_string(n.integer); break;
    case Node::Kind::UNSIGNED: out += std::to_string(n.unsignedValue); break;
    case Node::Kind::DOUBLE: writeDouble(n.number, out); break;
    case Node::Kind::STRING: writeString(n.text, out); break;
    case Node::Kind::ARRAY:
        out += '[';
        for (size_t i = 0; i < n.elements.size(); ++i) {
            if (i) {
                out += ',';
            }
            writeNode(n.elements[i], out);
        }
        out += ']';
        break;
    case Node::Kind::OBJECT:
        out += '{';
        for (size_t i = 0; i < n.members.size(); ++i) {
            if (i) {
                out += ',';
            }
            writeString(n.members[i].first, out);
            out += ':';
            writeNode(n.members[i].second, out);
        }
        out += '}';
        break;
    }
}

} // namespace

std::optional<Node> parse(std::string_view text) {
    Parser p{text};
    Node n;
    if (!p.value(n)) {
        return std::nullopt;
    }
    p.ws();
    if (p.i != text.size()) {
        return std::nullopt;
    }
    return n;
}

std::string write(const Node& node) {
    std::string out;
    writeNode(node, out);
    return out;
}

} // namespace creekdb::json
