#include "cell.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace creekdb::check {

Cell Cell::atom(std::string text, TypeID type) {
    Cell c;
    c.kind = Kind::ATOM;
    c.type = type;
    c.text = std::move(text);
    return c;
}

// ---------------------------------------------------------------------------------------------
// Small text helpers.

static std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

static std::string lower(std::string_view s) {
    std::string r(s);
    for (auto& c : r) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return r;
}

static bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); i++) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

static bool isInternalField(std::string_view name) {
    return name == "_ID" || name == "_SRC" || name == "_DST" || name == "_LABEL";
}

// ---------------------------------------------------------------------------------------------
// Scalar parsers.

bool parseInteger(std::string_view text, __int128& out) {
    text = trim(text);
    if (text.empty()) {
        return false;
    }
    bool negative = false;
    size_t i = 0;
    if (text[0] == '-' || text[0] == '+') {
        negative = text[0] == '-';
        i = 1;
    }
    if (i == text.size()) {
        return false;
    }
    unsigned __int128 v = 0;
    for (; i < text.size(); i++) {
        if (!std::isdigit(static_cast<unsigned char>(text[i]))) {
            return false;
        }
        v = v * 10 + static_cast<unsigned>(text[i] - '0');
    }
    out = negative ? -static_cast<__int128>(v) : static_cast<__int128>(v);
    return true;
}

bool parseDouble(std::string_view text, double& out) {
    text = trim(text);
    if (text.empty() || text.size() > 400) {
        return false;
    }
    std::string s(text);
    std::string l = lower(s);
    if (l == "nan" || l == "-nan") {
        out = std::nan("");
        return true;
    }
    if (l == "inf" || l == "infinity" || l == "+inf") {
        out = INFINITY;
        return true;
    }
    if (l == "-inf" || l == "-infinity") {
        out = -INFINITY;
        return true;
    }
    // Only decimal notation: no hex, no other words.
    for (char c : l) {
        if (!(std::isdigit(static_cast<unsigned char>(c)) || c == '.' || c == '-' || c == '+' ||
                c == 'e')) {
            return false;
        }
    }
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
}

static int64_t daysFromCivil(int64_t y, unsigned m, unsigned d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const auto yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

// Reads digits at text[pos..]; at least `minDigits`, at most `maxDigits`.
static bool readNumber(std::string_view text, size_t& pos, size_t minDigits, size_t maxDigits,
    int64_t& out) {
    size_t start = pos;
    out = 0;
    while (pos < text.size() && pos - start < maxDigits &&
           std::isdigit(static_cast<unsigned char>(text[pos]))) {
        out = out * 10 + (text[pos] - '0');
        pos++;
    }
    return pos - start >= minDigits;
}

static bool parseDatePrefix(std::string_view text, size_t& pos, int64_t& days) {
    bool negative = false;
    if (pos < text.size() && text[pos] == '-') {
        negative = true;
        pos++;
    }
    int64_t y, m, d;
    if (!readNumber(text, pos, 1, 9, y) || pos >= text.size() || text[pos++] != '-' ||
        !readNumber(text, pos, 1, 2, m) || pos >= text.size() || text[pos++] != '-' ||
        !readNumber(text, pos, 1, 2, d)) {
        return false;
    }
    if (m < 1 || m > 12 || d < 1 || d > 31) {
        return false;
    }
    days = daysFromCivil(negative ? -y : y, static_cast<unsigned>(m), static_cast<unsigned>(d));
    return true;
}

bool parseDate(std::string_view text, int64_t& days) {
    text = trim(text);
    size_t pos = 0;
    return parseDatePrefix(text, pos, days) && pos == text.size();
}

bool parseTimestamp(std::string_view text, int64_t& micros) {
    text = trim(text);
    size_t pos = 0;
    int64_t days;
    if (!parseDatePrefix(text, pos, days)) {
        return false;
    }
    micros = days * 86'400'000'000LL;
    if (pos == text.size()) {
        return true;
    }
    if (text[pos] != ' ' && text[pos] != 'T') {
        return false;
    }
    pos++;
    int64_t h, mi, s = 0;
    if (!readNumber(text, pos, 1, 2, h) || pos >= text.size() || text[pos++] != ':' ||
        !readNumber(text, pos, 2, 2, mi)) {
        return false;
    }
    int64_t frac = 0;
    if (pos < text.size() && text[pos] == ':') {
        pos++;
        if (!readNumber(text, pos, 2, 2, s)) {
            return false;
        }
        if (pos < text.size() && text[pos] == '.') {
            pos++;
            int digits = 0;
            while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) {
                if (digits < 6) {
                    frac = frac * 10 + (text[pos] - '0');
                    digits++;
                }
                pos++;
            }
            for (; digits < 6; digits++) {
                frac *= 10;
            }
        }
    }
    micros += ((h * 60 + mi) * 60 + s) * 1'000'000 + frac;
    // Time zone: Z, +hh, +hh:mm, +hhmm (possibly "Z+00:00").
    if (pos < text.size() && text[pos] == 'Z') {
        pos++;
    }
    if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
        int sign = text[pos] == '+' ? 1 : -1;
        pos++;
        int64_t th = 0, tm = 0;
        if (!readNumber(text, pos, 1, 2, th)) {
            return false;
        }
        if (pos < text.size() && text[pos] == ':') {
            pos++;
        }
        readNumber(text, pos, 0, 2, tm);
        micros -= sign * (th * 60 + tm) * 60'000'000LL;
    }
    return trim(text.substr(pos)).empty();
}

bool parseInterval(std::string_view text, int64_t& months, int64_t& days, int64_t& micros) {
    text = trim(text);
    months = days = micros = 0;
    if (text.empty()) {
        return false;
    }
    std::vector<std::string_view> tokens;
    size_t pos = 0;
    while (pos < text.size()) {
        while (pos < text.size() && text[pos] == ' ') {
            pos++;
        }
        size_t start = pos;
        while (pos < text.size() && text[pos] != ' ') {
            pos++;
        }
        if (pos > start) {
            tokens.push_back(text.substr(start, pos - start));
        }
    }
    bool any = false;
    for (size_t i = 0; i < tokens.size(); i++) {
        std::string_view t = tokens[i];
        if (t.find(':') != std::string_view::npos) {
            // [-]HH:MM:SS[.ffffff]
            int sign = 1;
            size_t p = 0;
            if (t[0] == '-') {
                sign = -1;
                p = 1;
            }
            int64_t h, m, s = 0, frac = 0;
            if (!readNumber(t, p, 1, 18, h) || p >= t.size() || t[p++] != ':' ||
                !readNumber(t, p, 1, 2, m)) {
                return false;
            }
            if (p < t.size() && t[p] == ':') {
                p++;
                if (!readNumber(t, p, 1, 2, s)) {
                    return false;
                }
            }
            if (p < t.size() && t[p] == '.') {
                p++;
                int digits = 0;
                while (p < t.size() && std::isdigit(static_cast<unsigned char>(t[p]))) {
                    if (digits < 6) {
                        frac = frac * 10 + (t[p] - '0');
                        digits++;
                    }
                    p++;
                }
                for (; digits < 6; digits++) {
                    frac *= 10;
                }
            }
            if (p != t.size()) {
                return false;
            }
            micros += sign * (((h * 60 + m) * 60 + s) * 1'000'000 + frac);
            any = true;
            continue;
        }
        __int128 n;
        if (!parseInteger(t, n) || i + 1 >= tokens.size()) {
            return false;
        }
        std::string unit = lower(tokens[++i]);
        auto v = static_cast<int64_t>(n);
        if (unit == "year" || unit == "years" || unit == "y") {
            months += 12 * v;
        } else if (unit == "month" || unit == "months" || unit == "mon" || unit == "mons") {
            months += v;
        } else if (unit == "day" || unit == "days" || unit == "d") {
            days += v;
        } else if (unit == "hour" || unit == "hours" || unit == "h") {
            micros += v * 3'600'000'000LL;
        } else if (unit == "minute" || unit == "minutes" || unit == "min" || unit == "mins" ||
                   unit == "m") {
            micros += v * 60'000'000LL;
        } else if (unit == "second" || unit == "seconds" || unit == "sec" || unit == "secs" ||
                   unit == "s") {
            micros += v * 1'000'000LL;
        } else if (unit == "millisecond" || unit == "milliseconds" || unit == "ms") {
            micros += v * 1'000LL;
        } else if (unit == "microsecond" || unit == "microseconds" || unit == "us") {
            micros += v;
        } else {
            return false;
        }
        any = true;
    }
    return any;
}

// ---------------------------------------------------------------------------------------------
// From engine values.

Cell cellFromValue(const Value& value) {
    if (value.isNull()) {
        return Cell::null();
    }
    const LogicalType& type = value.type();
    Cell c;
    switch (type.id()) {
    case TypeID::LIST:
    case TypeID::ARRAY:
        c.kind = Cell::Kind::LIST;
        for (const auto& child : value.children()) {
            c.children.push_back(cellFromValue(child));
        }
        return c;
    case TypeID::MAP:
        c.kind = Cell::Kind::MAP;
        for (const auto& entry : value.children()) {
            c.children.push_back(cellFromValue(entry.children().at(0)));
            c.children.push_back(cellFromValue(entry.children().at(1)));
        }
        return c;
    case TypeID::STRUCT:
    case TypeID::PATH:
    case TypeID::NODE:
    case TypeID::REL: {
        c.kind = type.id() == TypeID::NODE  ? Cell::Kind::NODE :
                 type.id() == TypeID::REL   ? Cell::Kind::REL :
                                              Cell::Kind::STRUCT;
        const auto& fields = type.fields();
        for (size_t i = 0; i < fields.size() && i < value.children().size(); i++) {
            const auto& name = fields[i].name;
            if (c.kind != Cell::Kind::STRUCT && name == "_LABEL") {
                c.text = value.children()[i].toString();
                continue;
            }
            if (c.kind != Cell::Kind::STRUCT && isInternalField(name)) {
                continue;
            }
            c.names.push_back(name);
            c.children.push_back(cellFromValue(value.children()[i]));
        }
        return c;
    }
    case TypeID::UNION:
        // The reference prints a union as its active member; so does toString().
        return cellFromValue(value.children().at(1 + value.children().at(0).get<uint8_t>()));
    default: return Cell::atom(value.toString(), type.id());
    }
}

// ---------------------------------------------------------------------------------------------
// From text.

namespace {

class TextParser {
public:
    explicit TextParser(std::string_view text) : s_(text) {}

    // Parses a value that ends at one of `stops` (or at the end of the text when stops is empty).
    bool value(std::string_view stops, Cell& out) {
        skipSpaces();
        size_t start = pos_;
        const bool inStruct = structValue_;
        structValue_ = false;
        bool ok;
        if (peek('[')) {
            ok = list(out);
        } else if (peek('{')) {
            ok = braces(out);
        } else if (peek('(') && looksLikeRel()) {
            ok = rel(out);
        } else {
            ok = atom(stops, out, inStruct);
        }
        if (!ok) {
            return false;
        }
        skipSpaces();
        out.raw = std::string(trim(s_.substr(start, pos_ - start)));
        out.nested = true;
        return true;
    }

    bool atEnd() {
        skipSpaces();
        return pos_ == s_.size();
    }

private:
    bool peek(char c) const { return pos_ < s_.size() && s_[pos_] == c; }
    void skipSpaces() {
        while (pos_ < s_.size() && s_[pos_] == ' ') {
            pos_++;
        }
    }

    bool atom(std::string_view stops, Cell& out, bool inStruct) {
        size_t start = pos_;
        while (pos_ < s_.size()) {
            if (stops.find(s_[pos_]) != std::string_view::npos) {
                // Inside a struct a comma only ends the value when a field name follows
                // ("name: b,c, age: 2" keeps "b,c").
                if (!(inStruct && s_[pos_] == ',' && !fieldFollows(pos_ + 1))) {
                    break;
                }
            }
            pos_++;
        }
        out = Cell::atom(std::string(trim(s_.substr(start, pos_ - start))));
        return true;
    }

    bool list(Cell& out) {
        pos_++; // [
        out = Cell{};
        out.kind = Cell::Kind::LIST;
        skipSpaces();
        if (peek(']')) {
            pos_++;
            return true;
        }
        while (true) {
            Cell item;
            if (!value(",]", item)) {
                return false;
            }
            out.children.push_back(std::move(item));
            if (peek(',')) {
                pos_++;
                continue;
            }
            if (peek(']')) {
                pos_++;
                return true;
            }
            return false;
        }
    }

    // Position of the first character of `chars` at nesting depth 0 after pos_, or npos.
    size_t findTopLevel(std::string_view needle) const {
        int depth = 0;
        for (size_t i = pos_; i < s_.size(); i++) {
            char c = s_[i];
            if (depth == 0 && s_.substr(i, needle.size()) == needle) {
                return i;
            }
            if (c == '[' || c == '{' || c == '(') {
                depth++;
            } else if (c == ']' || c == '}' || c == ')') {
                if (depth == 0) {
                    return std::string_view::npos;
                }
                depth--;
            }
        }
        return std::string_view::npos;
    }

    bool braces(Cell& out) {
        pos_++; // {
        skipSpaces();
        out = Cell{};
        if (peek('}')) {
            pos_++;
            out.kind = Cell::Kind::STRUCT;
            return true;
        }
        size_t colon = findTopLevel(": ");
        size_t colonEnd = findTopLevel(":}");
        size_t colonComma = findTopLevel(":,");
        colon = std::min({colon, colonEnd, colonComma});
        size_t equals = findTopLevel("=");
        bool isMap = equals != std::string_view::npos && (colon == std::string_view::npos || equals < colon);
        out.kind = isMap ? Cell::Kind::MAP : Cell::Kind::STRUCT;
        while (true) {
            if (isMap) {
                Cell key, val;
                if (!value("=", key) || !peek('=')) {
                    return false;
                }
                pos_++;
                if (!value(",}", val)) {
                    return false;
                }
                out.children.push_back(std::move(key));
                out.children.push_back(std::move(val));
            } else {
                skipSpaces();
                size_t start = pos_;
                while (pos_ < s_.size() && s_[pos_] != ':' && s_[pos_] != '}' && s_[pos_] != ',') {
                    pos_++;
                }
                if (!peek(':')) {
                    return false;
                }
                std::string name(trim(s_.substr(start, pos_ - start)));
                pos_++;
                Cell val;
                structValue_ = true;
                bool ok = value(",}", val);
                structValue_ = false;
                if (!ok) {
                    return false;
                }
                out.names.push_back(std::move(name));
                out.children.push_back(std::move(val));
            }
            if (peek(',')) {
                pos_++;
                continue;
            }
            if (peek('}')) {
                pos_++;
                break;
            }
            return false;
        }
        if (!isMap) {
            classifyStruct(out);
        }
        return true;
    }

    // Kuzu prints a relationship as (0:1)-{_LABEL: R, _ID: 2:0, ...}->(0:2).
    bool looksLikeRel() const {
        size_t close = s_.find(')', pos_);
        return close != std::string_view::npos && s_.substr(close, 3) == ")-{";
    }

    bool rel(Cell& out) {
        size_t close = s_.find(')', pos_);
        pos_ = close + 2; // past ")-"
        if (!braces(out) || s_.substr(pos_, 3) != "->(") {
            return false;
        }
        size_t end = s_.find(')', pos_ + 3);
        if (end == std::string_view::npos) {
            return false;
        }
        pos_ = end + 1;
        if (out.kind != Cell::Kind::REL) {
            // braces() saw no _SRC; it is a relationship anyway.
            out.kind = Cell::Kind::REL;
        }
        return true;
    }

    static void classifyStruct(Cell& c) {
        bool hasLabel = false, hasId = false, hasSrc = false;
        for (const auto& n : c.names) {
            hasLabel |= n == "_LABEL";
            hasId |= n == "_ID";
            hasSrc |= n == "_SRC";
        }
        if (!hasLabel || !(hasId || hasSrc)) {
            return;
        }
        c.kind = hasSrc ? Cell::Kind::REL : Cell::Kind::NODE;
        Cell stripped;
        stripped.kind = c.kind;
        for (size_t i = 0; i < c.names.size(); i++) {
            if (c.names[i] == "_LABEL") {
                stripped.text = c.children[i].kind == Cell::Kind::ATOM ? c.children[i].text : "";
            } else if (!isInternalField(c.names[i])) {
                stripped.names.push_back(c.names[i]);
                stripped.children.push_back(std::move(c.children[i]));
            }
        }
        c = std::move(stripped);
    }

    // An identifier followed by ':' and a space, ',', '}' or the end.
    bool fieldFollows(size_t p) const {
        while (p < s_.size() && s_[p] == ' ') {
            p++;
        }
        size_t start = p;
        while (p < s_.size() && (std::isalnum(static_cast<unsigned char>(s_[p])) || s_[p] == '_')) {
            p++;
        }
        if (p == start || p >= s_.size() || s_[p] != ':') {
            return false;
        }
        return p + 1 == s_.size() || s_[p + 1] == ' ' || s_[p + 1] == ',' || s_[p + 1] == '}';
    }

    std::string_view s_;
    size_t pos_ = 0;
    bool structValue_ = false;
};

} // namespace

Cell parseCell(std::string_view text, std::string_view nullToken) {
    // The raw text stays verbatim: a string value compares with it exactly, including leading or
    // trailing spaces.
    const std::string verbatim(text);
    text = trim(text);
    if (!nullToken.empty() && text == nullToken) {
        return Cell::null();
    }
    if (!text.empty() && (text.front() == '[' || text.front() == '{' || text.front() == '(')) {
        TextParser parser(text);
        Cell c;
        if (parser.value("", c) && parser.atEnd()) {
            // A REL keeps its own kind; the raw text is the whole cell.
            c.raw = verbatim;
            return c;
        }
    }
    Cell c = Cell::atom(std::string(text));
    c.raw = verbatim;
    return c;
}

// ---------------------------------------------------------------------------------------------
// Comparison.

static bool isTextType(TypeID t) {
    return t == TypeID::STRING || t == TypeID::BLOB || t == TypeID::JSON;
}

static bool nullish(const Cell& c) {
    return c.kind == Cell::Kind::NUL ||
           (c.kind == Cell::Kind::ATOM && c.text.empty() && c.type == TypeID::ANY);
}

static bool doublesClose(double x, double y, double absolute, double relative) {
    if (std::isnan(x) || std::isnan(y)) {
        return std::isnan(x) && std::isnan(y);
    }
    if (std::isinf(x) || std::isinf(y)) {
        return x == y;
    }
    return std::fabs(x - y) <= absolute + relative * std::max(std::fabs(x), std::fabs(y));
}

static bool genericEqual(const std::string& a, const std::string& b, const Tolerance& tol) {
    if (iequals(a, b) && (iequals(a, "true") || iequals(a, "false"))) {
        return true;
    }
    double x, y;
    if (parseDouble(a, x) && parseDouble(b, y)) {
        return doublesClose(x, y, tol.absolute, tol.relative);
    }
    int64_t t1, t2;
    if (parseTimestamp(a, t1) && parseTimestamp(b, t2)) {
        return t1 == t2;
    }
    int64_t m1, d1, u1, m2, d2, u2;
    if (parseInterval(a, m1, d1, u1) && parseInterval(b, m2, d2, u2)) {
        return m1 == m2 && d1 == d2 && u1 == u2;
    }
    return iequals(a, b) && a.size() == 36 && a[8] == '-'; // UUIDs
}

static bool atomsEqual(const Cell& a, const Cell& b, const Tolerance& tol) {
    if (a.text == b.text) {
        return true;
    }
    // Internal ids (table:offset) are system-specific, like _ID fields of nodes.
    if (a.type == TypeID::INTERNAL_ID || b.type == TypeID::INTERNAL_ID) {
        return true;
    }
    TypeID t = a.type != TypeID::ANY ? a.type : b.type;
    switch (t) {
    case TypeID::BOOL: return iequals(a.text, b.text);
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64: {
        __int128 x, y;
        if (parseInteger(a.text, x) && parseInteger(b.text, y)) {
            return x == y;
        }
        double dx, dy;
        return parseDouble(a.text, dx) && parseDouble(b.text, dy) && dx == dy;
    }
    case TypeID::FLOAT: {
        double x, y;
        return parseDouble(a.text, x) && parseDouble(b.text, y) &&
               doublesClose(x, y, std::max(tol.absolute, 1e-6), std::max(tol.relative, 1e-5));
    }
    case TypeID::DOUBLE:
    case TypeID::DECIMAL: {
        double x, y;
        return parseDouble(a.text, x) && parseDouble(b.text, y) &&
               doublesClose(x, y, tol.absolute, tol.relative);
    }
    case TypeID::DATE: {
        int64_t x, y;
        if (parseDate(a.text, x) && parseDate(b.text, y)) {
            return x == y;
        }
        return parseTimestamp(a.text, x) && parseTimestamp(b.text, y) && x == y;
    }
    case TypeID::TIMESTAMP: {
        int64_t x, y;
        return parseTimestamp(a.text, x) && parseTimestamp(b.text, y) && x == y;
    }
    case TypeID::INTERVAL: {
        int64_t m1, d1, u1, m2, d2, u2;
        return parseInterval(a.text, m1, d1, u1) && parseInterval(b.text, m2, d2, u2) &&
               m1 == m2 && d1 == d2 && u1 == u2;
    }
    case TypeID::UUID: return iequals(a.text, b.text);
    case TypeID::JSON:
    case TypeID::STRING:
    case TypeID::BLOB: return false;
    case TypeID::ANY: return genericEqual(a.text, b.text, tol);
    default:
        // PERIOD, INTERNAL_ID and anything else: text, then generic.
        return genericEqual(a.text, b.text, tol);
    }
}

// Text produced from a value (CAST(x AS STRING), string(x), list_to_string, ...) has no
// compatibility requirement: the same value printed differently is the same answer.
static bool sameValueText(const std::string& ours, const std::string& theirs, const Tolerance& tol) {
    auto squeeze = [](const std::string& s) {
        std::string r;
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == ' ' && i > 0 && s[i - 1] == ',') {
                continue;
            }
            r += static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
        }
        return r;
    };
    if (squeeze(ours) == squeeze(theirs)) {
        return true;
    }
    Tolerance strict = tol;
    strict.textOfValues = false;
    return cellsEqual(parseCell(ours), parseCell(theirs), strict);
}

static const Cell* findField(const Cell& c, const std::string& name) {
    for (size_t i = 0; i < c.names.size(); i++) {
        if (iequals(c.names[i], name)) {
            return &c.children[i];
        }
    }
    return nullptr;
}

static bool fieldsEqual(const Cell& a, const Cell& b, const Tolerance& tol) {
    for (size_t i = 0; i < a.names.size(); i++) {
        const Cell* other = findField(b, a.names[i]);
        if (other ? !cellsEqual(a.children[i], *other, tol) : !nullish(a.children[i])) {
            return false;
        }
    }
    for (size_t i = 0; i < b.names.size(); i++) {
        if (!findField(a, b.names[i]) && !nullish(b.children[i])) {
            return false;
        }
    }
    return true;
}

// The shell prints strings inside lists without quotes, so a string containing a comma cannot be
// told from two strings: compare a list of engine strings with the text of the printed list.
static bool stringListMatchesText(const Cell& typed, const Cell& parsed) {
    if (parsed.raw.empty() || typed.children.empty()) {
        return false;
    }
    std::string text = "[";
    for (size_t i = 0; i < typed.children.size(); i++) {
        const Cell& c = typed.children[i];
        if (c.kind == Cell::Kind::ATOM && isTextType(c.type)) {
            text += (i ? "," : "") + c.text;
        } else if (c.kind == Cell::Kind::NUL) {
            text += i ? "," : "";
        } else {
            return false;
        }
    }
    return text + "]" == parsed.raw;
}

// The shell prints a list holding one NULL as [].
static bool isSingleNullList(const Cell& c) {
    return c.children.size() == 1 && nullish(c.children[0]);
}

bool cellsEqual(const Cell& a, const Cell& b, const Tolerance& tol) {
    // An engine string against text of any shape: compare the text as written.
    if (a.kind == Cell::Kind::ATOM && isTextType(a.type) && b.type == TypeID::ANY &&
        !b.raw.empty()) {
        return a.text == b.raw || (b.nested && trim(a.text) == b.raw) ||
               (tol.textOfValues && sameValueText(a.text, b.raw, tol));
    }
    if (b.kind == Cell::Kind::ATOM && isTextType(b.type) && a.type == TypeID::ANY &&
        !a.raw.empty()) {
        return b.text == a.raw || (a.nested && trim(b.text) == a.raw) ||
               (tol.textOfValues && sameValueText(b.text, a.raw, tol));
    }
    if (a.kind == Cell::Kind::NUL || b.kind == Cell::Kind::NUL) {
        const Cell& other = a.kind == Cell::Kind::NUL ? b : a;
        return nullish(other);
    }
    if (a.kind != b.kind) {
        // A recursive relationship printed as {_NODES: [...], _RELS: [...]} against a list of rels.
        const Cell* s = a.kind == Cell::Kind::STRUCT ? &a : b.kind == Cell::Kind::STRUCT ? &b : nullptr;
        const Cell* l = a.kind == Cell::Kind::LIST ? &a : b.kind == Cell::Kind::LIST ? &b : nullptr;
        if (s && l) {
            if (const Cell* rels = findField(*s, "_RELS")) {
                return cellsEqual(*rels, *l, tol);
            }
        }
        // A list of strings whose text does not parse as a list: compare the text.
        const Cell* t = a.kind == Cell::Kind::ATOM ? &a : b.kind == Cell::Kind::ATOM ? &b : nullptr;
        if (l && t && stringListMatchesText(*l, *t)) {
            return true;
        }
        // {} prints the same for an empty map and an empty struct.
        if ((a.kind == Cell::Kind::MAP || a.kind == Cell::Kind::STRUCT) &&
            (b.kind == Cell::Kind::MAP || b.kind == Cell::Kind::STRUCT)) {
            return a.children.empty() && b.children.empty();
        }
        return false;
    }
    switch (a.kind) {
    case Cell::Kind::ATOM: return atomsEqual(a, b, tol);
    case Cell::Kind::LIST:
        if (stringListMatchesText(a, b) || stringListMatchesText(b, a)) {
            return true;
        }
        if ((a.children.empty() && isSingleNullList(b)) || (b.children.empty() && isSingleNullList(a))) {
            return true;
        }
        [[fallthrough]];
    case Cell::Kind::MAP:
        if (a.children.size() != b.children.size()) {
            return false;
        }
        for (size_t i = 0; i < a.children.size(); i++) {
            if (!cellsEqual(a.children[i], b.children[i], tol)) {
                return false;
            }
        }
        return true;
    case Cell::Kind::STRUCT: return fieldsEqual(a, b, tol);
    case Cell::Kind::NODE:
    case Cell::Kind::REL: return a.text == b.text && fieldsEqual(a, b, tol);
    case Cell::Kind::NUL: return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// Sort keys and rendering.

static std::string numberKey(double v) {
    if (std::isnan(v)) {
        return "Nnan";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "N%.4e", v == 0 ? 0.0 : v);
    return buf;
}

std::string sortKey(const Cell& c) {
    switch (c.kind) {
    case Cell::Kind::NUL: return "\x01";
    case Cell::Kind::ATOM: {
        if (c.text.empty() && (c.type == TypeID::ANY || isTextType(c.type))) {
            return "\x01";
        }
        if (c.type == TypeID::INTERNAL_ID) {
            return "X"; // internal ids compare equal to anything (see atomsEqual)
        }
        // The key depends on the text only, not on the type: one side is typed (our engine), the
        // other usually not (printed by the reference), and both must get the same key.
        if (iequals(c.text, "true") || iequals(c.text, "false")) {
            return "B" + lower(c.text);
        }
        __int128 i;
        if (parseInteger(c.text, i)) {
            // Exact: ids must not collide.
            bool negative = i < 0;
            unsigned __int128 m = negative ? -static_cast<unsigned __int128>(i) : static_cast<unsigned __int128>(i);
            std::string digits;
            do {
                digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(m % 10)));
                m /= 10;
            } while (m != 0);
            return std::string("I") + (negative ? "-" : "") + digits;
        }
        double d;
        if (parseDouble(c.text, d)) {
            return numberKey(d);
        }
        int64_t t;
        if (parseTimestamp(c.text, t)) {
            return "T" + std::to_string(t);
        }
        return "S" + c.text;
    }
    case Cell::Kind::LIST: {
        std::string k = "[";
        if (isSingleNullList(c)) {
            return "[]"; // prints like the empty list
        }
        for (const auto& child : c.children) {
            k += sortKey(child) + "\x02";
        }
        return k + "]";
    }
    case Cell::Kind::MAP: {
        std::string k = "M{";
        for (const auto& child : c.children) {
            k += sortKey(child) + "\x02";
        }
        return k + "}";
    }
    case Cell::Kind::STRUCT:
    case Cell::Kind::NODE:
    case Cell::Kind::REL: {
        std::vector<std::string> parts;
        for (size_t i = 0; i < c.names.size(); i++) {
            if (!nullish(c.children[i])) {
                parts.push_back(lower(c.names[i]) + "=" + sortKey(c.children[i]));
            }
        }
        std::sort(parts.begin(), parts.end());
        std::string k = (c.kind == Cell::Kind::STRUCT ? "{" : c.kind == Cell::Kind::NODE ? "(" : "<") + c.text;
        for (const auto& p : parts) {
            k += "\x02" + p;
        }
        return k + "}";
    }
    }
    return "";
}

std::string render(const Cell& c) {
    switch (c.kind) {
    case Cell::Kind::NUL: return "NULL";
    case Cell::Kind::ATOM: return c.text;
    case Cell::Kind::LIST: {
        std::string s = "[";
        for (size_t i = 0; i < c.children.size(); i++) {
            s += (i ? ", " : "") + render(c.children[i]);
        }
        return s + "]";
    }
    case Cell::Kind::MAP: {
        std::string s = "{";
        for (size_t i = 0; i + 1 < c.children.size(); i += 2) {
            s += (i ? ", " : "") + render(c.children[i]) + "=" + render(c.children[i + 1]);
        }
        return s + "}";
    }
    case Cell::Kind::STRUCT:
    case Cell::Kind::NODE:
    case Cell::Kind::REL: {
        std::string s = c.kind == Cell::Kind::NODE ? "(:" + c.text + " {" :
                        c.kind == Cell::Kind::REL  ? "[:" + c.text + " {" :
                                                     "{";
        for (size_t i = 0; i < c.names.size(); i++) {
            s += (i ? ", " : "") + c.names[i] + ": " + render(c.children[i]);
        }
        return s + (c.kind == Cell::Kind::NODE ? "})" : c.kind == Cell::Kind::REL ? "}]" : "}");
    }
    }
    return "";
}

} // namespace creekdb::check
