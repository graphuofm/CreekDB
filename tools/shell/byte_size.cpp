#include "byte_size.h"

#include <cctype>
#include <map>
#include <string>

namespace creekdb::shell {

namespace {
std::string trim(std::string_view s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string_view::npos) {
        return "";
    }
    const auto e = s.find_last_not_of(" \t\r\n");
    return std::string(s.substr(b, e - b + 1));
}

std::string lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}
} // namespace

bool parseByteSize(std::string_view text, uint64_t& bytes) {
    const std::string t = trim(text);
    size_t i = 0;
    while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) {
        ++i;
    }
    if (i == 0 || i > 19) {
        return false;
    }
    const uint64_t number = std::stoull(t.substr(0, i));
    std::string unit = lower(trim(t.substr(i)));
    for (const char* suffix : {"ib", "b"}) {
        const std::string s = suffix;
        if (unit.size() > s.size() && unit.compare(unit.size() - s.size(), s.size(), s) == 0) {
            unit.erase(unit.size() - s.size());
            break;
        }
    }
    static const std::map<std::string, int> shifts = {{"", 0}, {"b", 0}, {"k", 10}, {"m", 20},
                                                      {"g", 30}, {"t", 40}};
    const auto it = shifts.find(unit);
    if (it == shifts.end() || (it->second > 0 && number > (UINT64_MAX >> it->second))) {
        return false;
    }
    bytes = number << it->second;
    return true;
}

} // namespace creekdb::shell
