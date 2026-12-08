#include "common/redact.h"

#include <cctype>

namespace creekdb {
namespace {

bool wordChar(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
}

bool secretKey(std::string key) {
    for (char& c : key) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (key == "pwd") {
        return true;
    }
    for (const char* part : {"password", "passwd", "secret", "token", "api_key", "apikey"}) {
        if (key.find(part) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool valueEnd(char c) {
    return std::isspace(static_cast<unsigned char>(c)) || c == '\'' || c == '"' || c == '&' || c == ';' ||
           c == ',' || c == ')' || c == '}' || c == ']';
}

// The value after key= (or key 'value'): a quoted literal to its closing quote, else to a delimiter.
// Returns where it ends; writes *** (quoted if the value was) to out.
size_t redactValue(const std::string& s, size_t i, std::string& out) {
    if (i < s.size() && (s[i] == '\'' || s[i] == '"')) {
        const char quote = s[i];
        size_t j = i + 1;
        while (j < s.size()) {
            if (s[j] == '\\' && j + 1 < s.size()) {
                j += 2;
                continue;
            }
            if (s[j] == quote) {
                if (j + 1 < s.size() && s[j + 1] == quote) { // doubled quote inside the literal
                    j += 2;
                    continue;
                }
                break;
            }
            ++j;
        }
        out += quote;
        out += "***";
        if (j < s.size()) {
            out += quote;
            return j + 1;
        }
        return j;
    }
    size_t j = i;
    while (j < s.size() && !valueEnd(s[j])) {
        ++j;
    }
    if (j > i) {
        out += "***";
    }
    return j;
}

// scheme://user:password@host -> scheme://user:***@host
std::string redactUserinfo(const std::string& s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t p = s.find("://", i);
        if (p == std::string::npos) {
            out.append(s, i, std::string::npos);
            break;
        }
        const size_t start = p + 3;
        size_t end = start;
        while (end < s.size() && s[end] != '/' && s[end] != '?' && s[end] != '#' && !valueEnd(s[end])) {
            ++end;
        }
        const size_t at = s.rfind('@', end);
        out.append(s, i, start - i);
        if (at != std::string::npos && at >= start) {
            const size_t colon = s.find(':', start);
            if (colon != std::string::npos && colon < at) {
                out.append(s, start, colon + 1 - start);
                out += "***";
                out.append(s, at, end - at);
            } else {
                out.append(s, start, end - start);
            }
        } else {
            out.append(s, start, end - start);
        }
        i = end;
    }
    return out;
}

} // namespace

std::string redactSecrets(const std::string& text) {
    const std::string s = redactUserinfo(text);
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (!wordChar(s[i]) || (i > 0 && wordChar(s[i - 1]))) {
            out += s[i++];
            continue;
        }
        size_t j = i;
        while (j < s.size() && wordChar(s[j])) {
            ++j;
        }
        const std::string word = s.substr(i, j - i);
        out += word;
        i = j;
        if (!secretKey(word)) {
            continue;
        }
        size_t k = i;
        while (k < s.size() && (s[k] == ' ' || s[k] == '\t')) {
            ++k;
        }
        bool assigned = false;
        if (k < s.size() && (s[k] == '=' || (s[k] == ':' && (k + 1 >= s.size() || s[k + 1] != '/')))) {
            assigned = true;
            ++k;
            while (k < s.size() && (s[k] == ' ' || s[k] == '\t')) {
                ++k;
            }
        } else if (k > i && k < s.size() && (s[k] == '\'' || s[k] == '"')) {
            assigned = true; // option style: key 'value'
        }
        if (!assigned) {
            continue;
        }
        out.append(s, i, k - i);
        i = redactValue(s, k, out);
    }
    return out;
}

} // namespace creekdb
