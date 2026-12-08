#include "result_printer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace creekdb::shell {

namespace {

bool isNumeric(const LogicalType& type) {
    switch (type.id()) {
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::FLOAT:
    case TypeID::DOUBLE:
    case TypeID::DECIMAL: return true;
    default: return false;
    }
}

// Decodes the code point at s[i]; returns its byte length (1 for invalid bytes).
size_t decode(std::string_view s, size_t i, uint32_t& cp) {
    const auto b = static_cast<unsigned char>(s[i]);
    size_t len = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 1;
    if (len == 1 || i + len > s.size()) {
        cp = b;
        return 1;
    }
    cp = b & (0xFF >> (len + 1));
    for (size_t k = 1; k < len; ++k) {
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    }
    return len;
}

int codePointWidth(uint32_t cp) {
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x200B && cp <= 0x200F) || cp == 0xFEFF ||
        (cp >= 0xFE00 && cp <= 0xFE0F)) {
        return 0; // combining marks, zero-width characters, variation selectors
    }
    if ((cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0x303E) ||
        (cp >= 0x3041 && cp <= 0xA4CF) || (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xFE30 && cp <= 0xFE4F) ||
        (cp >= 0xFF00 && cp <= 0xFF60) || (cp >= 0xFFE0 && cp <= 0xFFE6) ||
        (cp >= 0x1F300 && cp <= 0x1F64F) || (cp >= 0x1F900 && cp <= 0x1F9FF) ||
        (cp >= 0x20000 && cp <= 0x3FFFD)) {
        return 2;
    }
    return 1;
}

// Cuts text to at most `width` columns, ending in "…" when something was cut.
std::string fit(const std::string& text, size_t width) {
    if (displayWidth(text) <= width) {
        return text;
    }
    std::string out;
    size_t used = 0;
    for (size_t i = 0; i < text.size();) {
        uint32_t cp;
        const size_t len = decode(text, i, cp);
        const size_t w = static_cast<size_t>(codePointWidth(cp));
        if (used + w + 1 > width) {
            break;
        }
        out.append(text, i, len);
        used += w;
        i += len;
    }
    return out + "…";
}

void appendEscaped(std::string& out, unsigned char byte) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "\\x%02x", byte);
    out += buf;
}

bool isC0(unsigned char u) {
    return u < 0x20 || u == 0x7F;
}

// Control characters made visible, so that a cell stays on one line.
std::string visible(const std::string& text) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        const auto u = static_cast<unsigned char>(c);
        switch (c) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (isC0(u)) {
                appendEscaped(out, u);
            } else if (u == 0xC2 && i + 1 < text.size() && (static_cast<unsigned char>(text[i + 1]) & 0xE0) == 0x80) {
                out += "\\u{";
                appendEscaped(out, static_cast<unsigned char>(text[++i]));
                out.erase(out.size() - 4, 2); // "\x9b" -> "9b"
                out += "}";
            } else {
                out += c;
            }
        }
    }
    return out;
}

// True if a spreadsheet would evaluate the cell (A-16); plain numbers such as -12 stay as they are.
bool looksLikeFormula(const std::string& text) {
    if (text.empty() || std::string_view("=+-@\t\r").find(text[0]) == std::string_view::npos) {
        return false;
    }
    if (text[0] == '+' || text[0] == '-') {
        char* end = nullptr;
        std::strtod(text.c_str(), &end);
        if (end != text.c_str() && *end == '\0') {
            return false;
        }
    }
    return true;
}

std::string pad(const std::string& text, size_t width, bool right) {
    const size_t w = displayWidth(text);
    const std::string spaces(width > w ? width - w : 0, ' ');
    return right ? spaces + text : text + spaces;
}

std::string repeat(const char* s, size_t n) {
    std::string out;
    for (size_t i = 0; i < n; ++i) {
        out += s;
    }
    return out;
}

std::string jsonString(const std::string& s) {
    std::string out = "\"";
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        const auto u = static_cast<unsigned char>(c);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (u < 0x20 || u == 0x7F) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", u);
                out += buf;
            } else if (u < 0x80) {
                out += c;
            } else {
                // A-16: invalid UTF-8 would make the whole output unparsable; C1 controls are escaped.
                const size_t len = (u & 0xE0) == 0xC0 ? 2 : (u & 0xF0) == 0xE0 ? 3 : (u & 0xF8) == 0xF0 ? 4 : 0;
                bool valid = len != 0 && i + len <= s.size();
                uint32_t cp = len == 0 ? 0 : u & (0xFF >> (len + 1));
                for (size_t k = 1; valid && k < len; ++k) {
                    const auto next = static_cast<unsigned char>(s[i + k]);
                    valid = (next & 0xC0) == 0x80;
                    cp = (cp << 6) | (next & 0x3F);
                }
                valid = valid && cp >= (len == 2 ? 0x80u : len == 3 ? 0x800u : 0x10000u) && cp <= 0x10FFFF &&
                        !(cp >= 0xD800 && cp <= 0xDFFF);
                if (!valid) {
                    out += "\xEF\xBF\xBD"; // U+FFFD
                } else if (cp < 0xA0) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
                    out += buf;
                    i += len - 1;
                } else {
                    out.append(s, i, len);
                    i += len - 1;
                }
            }
        }
    }
    return out + "\"";
}

std::string rowsNote(uint64_t total, uint64_t columns, uint64_t shown) {
    std::string note = "(" + std::to_string(total) + (total == 1 ? " row, " : " rows, ") +
                       std::to_string(columns) + (columns == 1 ? " column" : " columns");
    if (shown < total) {
        note += "; " + std::to_string(total - shown) + " more rows not shown";
    }
    return note + ")";
}

} // namespace

bool parseOutputMode(std::string_view name, OutputMode& mode) {
    std::string lower;
    for (char c : name) {
        lower += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    static const std::pair<const char*, OutputMode> modes[] = {
        {"box", OutputMode::BOX},     {"table", OutputMode::BOX},  {"csv", OutputMode::CSV},
        {"tsv", OutputMode::TSV},     {"json", OutputMode::JSON},  {"jsonl", OutputMode::JSONL},
        {"markdown", OutputMode::MARKDOWN}, {"md", OutputMode::MARKDOWN}};
    for (const auto& [n, m] : modes) {
        if (lower == n) {
            mode = m;
            return true;
        }
    }
    return false;
}

const char* outputModeName(OutputMode mode) {
    switch (mode) {
    case OutputMode::BOX: return "box";
    case OutputMode::CSV: return "csv";
    case OutputMode::TSV: return "tsv";
    case OutputMode::JSON: return "json";
    case OutputMode::JSONL: return "jsonl";
    case OutputMode::MARKDOWN: return "markdown";
    }
    return "?";
}

size_t displayWidth(std::string_view text) {
    size_t width = 0;
    for (size_t i = 0; i < text.size();) {
        uint32_t cp;
        i += decode(text, i, cp);
        width += static_cast<size_t>(codePointWidth(cp));
    }
    return width;
}

std::string escapeControls(std::string_view text, bool keepLayout) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        const auto u = static_cast<unsigned char>(text[i]);
        if (keepLayout && (u == '\n' || u == '\t')) {
            out += text[i];
        } else if (isC0(u)) {
            appendEscaped(out, u);
        } else if (u == 0xC2 && i + 1 < text.size() && (static_cast<unsigned char>(text[i + 1]) & 0xE0) == 0x80) {
            out += "\\u{";
            appendEscaped(out, static_cast<unsigned char>(text[++i]));
            out.erase(out.size() - 4, 2);
            out += "}";
        } else {
            out += text[i];
        }
    }
    return out;
}

std::string csvField(const std::string& text) {
    const bool quote = text.find_first_of(",\"\n\r") != std::string::npos ||
                       (!text.empty() && (text.front() == ' ' || text.back() == ' '));
    if (!quote) {
        return text;
    }
    std::string out = "\"";
    for (char c : text) {
        out += c;
        if (c == '"') {
            out += '"';
        }
    }
    return out + "\"";
}

std::string toJson(const Value& value) {
    if (value.isNull()) {
        return "null";
    }
    const LogicalType& type = value.type();
    switch (type.id()) {
    case TypeID::ANY: return "null";
    case TypeID::BOOL: return value.get<uint8_t>() ? "true" : "false";
    case TypeID::FLOAT:
    case TypeID::DOUBLE: {
        const double d = type.id() == TypeID::FLOAT ? value.get<float>() : value.get<double>();
        return std::isfinite(d) ? value.toString() : "null";
    }
    case TypeID::INT8:
    case TypeID::INT16:
    case TypeID::INT32:
    case TypeID::INT64:
    case TypeID::UINT8:
    case TypeID::UINT16:
    case TypeID::UINT32:
    case TypeID::UINT64:
    case TypeID::DECIMAL: return value.toString();
    case TypeID::INTERNAL_ID: {
        const auto id = static_cast<uint64_t>(value.get<int64_t>());
        return "{\"table\": " + std::to_string(id >> 48) +
               ", \"offset\": " + std::to_string(id & ((uint64_t{1} << 48) - 1)) + "}";
    }
    case TypeID::PERIOD: {
        const auto& c = value.children();
        const bool unbounded = !c[1].isNull() && c[1].get<int64_t>() == INT64_MAX;
        if (value.type().pointType() == TypeID::INT64) { // TT-01: integer bounds print as integers
            return "{\"start\": " + std::to_string(c[0].get<int64_t>()) + ", \"end\": " +
                   (unbounded ? "null" : std::to_string(c[1].get<int64_t>())) + "}";
        }
        return "{\"start\": " + toJson(c[0]) + ", \"end\": " + (unbounded ? "null" : toJson(c[1])) + "}";
    }
    case TypeID::LIST:
    case TypeID::ARRAY: {
        std::string out = "[";
        for (size_t i = 0; i < value.children().size(); ++i) {
            out += (i ? ", " : "") + toJson(value.children()[i]);
        }
        return out + "]";
    }
    case TypeID::MAP: {
        std::string out = "[";
        for (size_t i = 0; i < value.children().size(); ++i) {
            const auto& entry = value.children()[i].children();
            out += std::string(i ? ", " : "") + "{\"key\": " + toJson(entry[0]) +
                   ", \"value\": " + toJson(entry[1]) + "}";
        }
        return out + "]";
    }
    case TypeID::STRUCT:
    case TypeID::NODE:
    case TypeID::REL:
    case TypeID::PATH: {
        const auto& fields = type.fields();
        std::string out = "{";
        for (size_t i = 0; i < value.children().size() && i < fields.size(); ++i) {
            out += (i ? ", " : "") + jsonString(fields[i].name) + ": " + toJson(value.children()[i]);
        }
        return out + "}";
    }
    default: return jsonString(value.toString()); // strings, dates, timestamps, intervals, UUID, BLOB
    }
}

TableView tableOf(const QueryResult& result) {
    TableView t;
    t.names = result.getColumnNames();
    t.types = result.getColumnTypes();
    t.numRows = result.getNumRows();
    t.value = [&result](uint64_t row, uint64_t column) { return result.getValue(row, column); };
    return t;
}

void printTable(std::ostream& out, const TableView& table, const PrintOptions& options) {
    const uint64_t columns = table.names.size();
    if (columns == 0) {
        return; // e.g. CREATE without RETURN: nothing to show
    }
    const uint64_t shown = options.maxRows == 0 ? table.numRows : std::min(table.numRows, options.maxRows);
    switch (options.mode) {
    case OutputMode::CSV:
    case OutputMode::TSV: {
        const bool csv = options.mode == OutputMode::CSV;
        auto field = [&](const std::string& raw) {
            std::string s = options.escapeControls ? escapeControls(raw, true) : raw;
            if (options.guardFormulas && looksLikeFormula(s)) {
                s.insert(s.begin(), '\'');
            }
            if (csv) {
                return csvField(s);
            }
            std::string o;
            for (char c : s) {
                o += c == '\t' ? std::string("\\t") : c == '\n' ? std::string("\\n") : c == '\\' ? std::string("\\\\") : std::string(1, c);
            }
            return o;
        };
        const char* sep = csv ? "," : "\t";
        for (uint64_t c = 0; c < columns; ++c) {
            out << (c ? sep : "") << field(table.names[c]);
        }
        out << "\n";
        for (uint64_t r = 0; r < shown; ++r) {
            for (uint64_t c = 0; c < columns; ++c) {
                out << (c ? sep : "") << field(table.value(r, c).toString());
            }
            out << "\n";
        }
        return;
    }
    case OutputMode::JSON:
    case OutputMode::JSONL: {
        const bool lines = options.mode == OutputMode::JSONL;
        if (!lines) {
            out << "[";
        }
        for (uint64_t r = 0; r < shown; ++r) {
            std::string row = "{";
            for (uint64_t c = 0; c < columns; ++c) {
                row += (c ? ", " : "") + jsonString(table.names[c]) + ": " + toJson(table.value(r, c));
            }
            row += "}";
            out << (lines ? "" : (r ? ",\n  " : "\n  ")) << row << (lines ? "\n" : "");
        }
        if (!lines) {
            out << (shown ? "\n]\n" : "]\n");
        }
        return;
    }
    case OutputMode::BOX:
    case OutputMode::MARKDOWN: break;
    }

    // Cells of the shown rows, made visible and cut to the column width.
    std::vector<std::string> types(columns);
    std::vector<size_t> widths(columns, 1);
    std::vector<std::vector<std::string>> cells(shown, std::vector<std::string>(columns));
    const size_t limit = std::max<size_t>(options.maxColumnWidth, 4);
    for (uint64_t c = 0; c < columns; ++c) {
        types[c] = c < table.types.size() ? table.types[c].toString() : "";
        widths[c] = std::max({widths[c], displayWidth(fit(visible(table.names[c]), limit)),
                              displayWidth(fit(types[c], limit))});
    }
    for (uint64_t r = 0; r < shown; ++r) {
        for (uint64_t c = 0; c < columns; ++c) {
            cells[r][c] = fit(visible(table.value(r, c).toString()), limit);
            widths[c] = std::max(widths[c], displayWidth(cells[r][c]));
        }
    }
    auto right = [&](uint64_t c) { return c < table.types.size() && isNumeric(table.types[c]); };

    if (options.mode == OutputMode::MARKDOWN) {
        auto escape = [](const std::string& s) {
            std::string o;
            for (char ch : s) {
                // A-16: a backslash before '|' must not undo the escape; no live HTML.
                switch (ch) {
                case '|': o += "\\|"; break;
                case '\\': o += "\\\\"; break;
                case '<': o += "&lt;"; break;
                case '&': o += "&amp;"; break;
                default: o += ch;
                }
            }
            return o;
        };
        out << "|";
        for (uint64_t c = 0; c < columns; ++c) {
            out << " " << escape(fit(visible(table.names[c]), limit)) << " |";
        }
        out << "\n|";
        for (uint64_t c = 0; c < columns; ++c) {
            out << " " << (right(c) ? "---:" : "---") << " |";
        }
        out << "\n";
        for (uint64_t r = 0; r < shown; ++r) {
            out << "|";
            for (uint64_t c = 0; c < columns; ++c) {
                out << " " << escape(cells[r][c]) << " |";
            }
            out << "\n";
        }
        if (options.footer) {
            out << "\n" << rowsNote(table.numRows, columns, shown) << "\n";
        }
        return;
    }

    auto rule = [&](const char* left, const char* mid, const char* rightEnd) {
        out << left;
        for (uint64_t c = 0; c < columns; ++c) {
            out << repeat("─", widths[c] + 2) << (c + 1 < columns ? mid : rightEnd);
        }
        out << "\n";
    };
    auto line = [&](const std::vector<std::string>& texts, bool alignNumbers) {
        out << "│";
        for (uint64_t c = 0; c < columns; ++c) {
            out << " " << pad(texts[c], widths[c], alignNumbers && right(c)) << " │";
        }
        out << "\n";
    };
    if (columns > 0) {
        std::vector<std::string> names(columns);
        for (uint64_t c = 0; c < columns; ++c) {
            names[c] = fit(visible(table.names[c]), limit);
            types[c] = fit(types[c], limit);
        }
        rule("┌", "┬", "┐");
        line(names, false);
        line(types, false);
        rule("├", "┼", "┤");
        for (uint64_t r = 0; r < shown; ++r) {
            line(cells[r], true);
        }
        if (shown < table.numRows) {
            line(std::vector<std::string>(columns, "…"), false);
        }
        rule("└", "┴", "┘");
    }
    if (options.footer) {
        out << rowsNote(table.numRows, columns, shown) << "\n";
    }
}

} // namespace creekdb::shell
