#include "parser/lexer.h"

#include <algorithm>

#include "creekdb/exception.h"

namespace creekdb::parser {

namespace {

// Decodes one UTF-8 code point starting at text[i]; returns its length in bytes, or 0 if the bytes
// are not valid UTF-8.
uint32_t decodeUtf8(std::string_view text, size_t i, uint32_t& cp) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    uint32_t len;
    if (b0 < 0x80) {
        cp = b0;
        return 1;
    } else if ((b0 & 0xE0) == 0xC0) {
        cp = b0 & 0x1F;
        len = 2;
    } else if ((b0 & 0xF0) == 0xE0) {
        cp = b0 & 0x0F;
        len = 3;
    } else if ((b0 & 0xF8) == 0xF0) {
        cp = b0 & 0x07;
        len = 4;
    } else {
        return 0;
    }
    if (i + len > text.size()) {
        return 0;
    }
    for (uint32_t k = 1; k < len; ++k) {
        const auto b = static_cast<unsigned char>(text[i + k]);
        if ((b & 0xC0) != 0x80) {
            return 0;
        }
        cp = (cp << 6) | (b & 0x3F);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
        cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    return len;
}

void appendUtf8(std::string& out, uint32_t cp) {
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

bool isUnicodeSpace(uint32_t cp) {
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000 ||
           cp == 0xFEFF;
}

// Non-ASCII code points that may appear in an unquoted name: everything except spaces and the
// punctuation / symbol blocks (so that e.g. an em dash is an error, not part of a name).
bool isUnicodeNameChar(uint32_t cp) {
    if (isUnicodeSpace(cp)) {
        return false;
    }
    if (cp >= 0x80 && cp <= 0xBF) { // Latin-1 punctuation and symbols
        return cp == 0xAA || cp == 0xB5 || cp == 0xBA;
    }
    if (cp == 0xD7 || cp == 0xF7) { // multiplication / division signs
        return false;
    }
    if ((cp >= 0x2000 && cp <= 0x206F) ||  // general punctuation
        (cp >= 0x2190 && cp <= 0x2BFF) ||  // arrows, mathematical operators, symbols
        (cp >= 0x3000 && cp <= 0x303F) ||  // CJK punctuation
        (cp >= 0xFE30 && cp <= 0xFE4F) ||  // CJK compatibility forms
        (cp >= 0xFF00 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
        (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65)) { // fullwidth punct.
        return false;
    }
    return true;
}

bool isAsciiNameStart(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool isDigit(char c) {
    return c >= '0' && c <= '9';
}

bool isHexDigit(char c) {
    return isDigit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

class Lexer {
public:
    explicit Lexer(std::string_view text) : text_(text) {}

    std::vector<Token> run() {
        std::vector<Token> tokens;
        while (true) {
            skipSpaceAndComments();
            Token token;
            token.pos = here();
            if (i_ >= text_.size()) {
                token.type = TokenType::END;
                token.end = static_cast<uint32_t>(i_);
                tokens.push_back(std::move(token));
                return tokens;
            }
            lexToken(token);
            token.end = static_cast<uint32_t>(i_);
            tokens.push_back(std::move(token));
        }
    }

private:
    SourcePos here() const { return SourcePos{static_cast<uint32_t>(i_), line_, column_}; }

    [[noreturn]] void fail(SourcePos pos, const std::string& message) const {
        throwSyntaxError(text_, pos, message);
    }

    char peekChar(size_t k = 0) const { return i_ + k < text_.size() ? text_[i_ + k] : '\0'; }

    // Advances over one code point, keeping line and column up to date.
    void advance() {
        const auto b = static_cast<unsigned char>(text_[i_]);
        if (b == '\n') {
            ++line_;
            column_ = 1;
            ++i_;
            return;
        }
        uint32_t cp;
        uint32_t len = b < 0x80 ? 1 : decodeUtf8(text_, i_, cp);
        if (len == 0) {
            fail(here(), "invalid UTF-8 byte sequence");
        }
        i_ += len;
        ++column_;
    }

    void advance(size_t n) {
        for (size_t k = 0; k < n; ++k) {
            advance();
        }
    }

    void skipSpaceAndComments() {
        while (i_ < text_.size()) {
            const char c = text_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
                advance();
            } else if (c == '/' && peekChar(1) == '/') {
                while (i_ < text_.size() && text_[i_] != '\n') {
                    advance();
                }
            } else if (c == '/' && peekChar(1) == '*') {
                const SourcePos start = here();
                advance(2);
                while (true) {
                    if (i_ >= text_.size()) {
                        fail(start, "unterminated comment");
                    }
                    if (text_[i_] == '*' && peekChar(1) == '/') {
                        advance(2);
                        break;
                    }
                    advance();
                }
            } else if (static_cast<unsigned char>(c) >= 0x80) {
                uint32_t cp;
                if (decodeUtf8(text_, i_, cp) == 0) {
                    fail(here(), "invalid UTF-8 byte sequence");
                }
                if (!isUnicodeSpace(cp)) {
                    return;
                }
                advance();
            } else {
                return;
            }
        }
    }

    // True if a name character starts at byte i (ASCII letter, digit, '_' or a non-ASCII name
    // character); sets len to its byte length.
    bool nameCharAt(size_t i, bool allowDigit, uint32_t& len) const {
        if (i >= text_.size()) {
            return false;
        }
        const char c = text_[i];
        if (isAsciiNameStart(c) || (allowDigit && isDigit(c))) {
            len = 1;
            return true;
        }
        if (static_cast<unsigned char>(c) < 0x80) {
            return false;
        }
        uint32_t cp;
        len = decodeUtf8(text_, i, cp);
        return len != 0 && isUnicodeNameChar(cp);
    }

    void lexWord(Token& token) {
        const size_t start = i_;
        uint32_t len;
        while (nameCharAt(i_, true, len)) {
            advance();
        }
        token.type = TokenType::WORD;
        token.text = std::string(text_.substr(start, i_ - start));
    }

    std::string lexQuotedName() {
        const SourcePos start = here();
        advance(); // `
        std::string name;
        while (true) {
            if (i_ >= text_.size()) {
                fail(start, "unterminated quoted name");
            }
            if (text_[i_] == '`') {
                if (peekChar(1) == '`') { // `` is an escaped backquote
                    name += '`';
                    advance(2);
                    continue;
                }
                advance();
                break;
            }
            const size_t before = i_;
            advance();
            name.append(text_.substr(before, i_ - before));
        }
        if (name.empty()) {
            fail(start, "a quoted name cannot be empty");
        }
        return name;
    }

    void lexNumber(Token& token) {
        const size_t start = i_;
        bool isDouble = false;
        if (text_[i_] == '.') { // .5
            isDouble = true;
            advance();
            while (isDigit(peekChar())) {
                advance();
            }
        } else {
            if (text_[i_] == '0' && isDigit(peekChar(1))) {
                fail(here(), "an integer literal cannot have leading zeros");
            }
            while (isDigit(peekChar())) {
                advance();
            }
            if (peekChar() == '.' && isDigit(peekChar(1))) {
                isDouble = true;
                advance();
                while (isDigit(peekChar())) {
                    advance();
                }
            }
        }
        if (peekChar() == 'e' || peekChar() == 'E') {
            size_t k = 1;
            if (peekChar(k) == '+' || peekChar(k) == '-') {
                ++k;
            }
            if (isDigit(peekChar(k))) {
                isDouble = true;
                advance(k);
                while (isDigit(peekChar())) {
                    advance();
                }
            }
        }
        token.type = isDouble ? TokenType::DOUBLE : TokenType::INTEGER;
        token.text = std::string(text_.substr(start, i_ - start));
    }

    uint32_t lexHex(size_t digits, SourcePos escapePos) {
        uint32_t value = 0;
        for (size_t k = 0; k < digits; ++k) {
            const char c = peekChar();
            if (!isHexDigit(c)) {
                fail(escapePos, "invalid unicode escape: expected " + std::to_string(digits) +
                                    " hexadecimal digits");
            }
            value = value * 16 + static_cast<uint32_t>(isDigit(c)               ? c - '0'
                                                       : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                                                                                : c - 'A' + 10);
            advance();
        }
        return value;
    }

    void lexString(Token& token) {
        const SourcePos start = here();
        const char quote = text_[i_];
        advance();
        std::string value;
        while (true) {
            if (i_ >= text_.size()) {
                fail(start, "unterminated string literal");
            }
            const char c = text_[i_];
            if (c == quote) {
                advance();
                break;
            }
            if (c == '\\') {
                const SourcePos escapePos = here();
                advance();
                if (i_ >= text_.size()) {
                    fail(start, "unterminated string literal");
                }
                const char e = text_[i_];
                switch (e) {
                case '\\':
                case '\'':
                case '"':
                // The reference implementation keeps the letter of these escapes rather than
                // producing a control character; query results must match it.
                case 'b':
                case 'B':
                case 'f':
                case 'F':
                case 'n':
                case 'N':
                case 'r':
                case 'R':
                case 't':
                case 'T':
                    value += e;
                    advance();
                    break;
                case 'u':
                case 'U': {
                    advance();
                    const uint32_t cp = lexHex(e == 'u' ? 4 : 8, escapePos);
                    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
                        fail(escapePos, "invalid unicode escape: not a code point");
                    }
                    appendUtf8(value, cp);
                    break;
                }
                default:
                    fail(escapePos, "invalid escape sequence in string literal");
                }
                continue;
            }
            const size_t before = i_;
            advance();
            value.append(text_.substr(before, i_ - before));
        }
        token.type = TokenType::STRING;
        token.text = std::move(value);
    }

    void punct(Token& token, TokenType type, size_t len) {
        token.type = type;
        token.text = std::string(text_.substr(i_, len));
        advance(len);
    }

    void lexToken(Token& token) {
        const char c = text_[i_];
        const char n = peekChar(1);
        uint32_t len;
        if (nameCharAt(i_, false, len)) {
            lexWord(token);
            return;
        }
        if (isDigit(c) || (c == '.' && isDigit(n))) {
            lexNumber(token);
            return;
        }
        switch (c) {
        case '`':
            token.type = TokenType::QUOTED_NAME;
            token.text = lexQuotedName();
            return;
        case '\'':
        case '"':
            lexString(token);
            return;
        case '$': {
            const SourcePos start = here();
            advance();
            if (peekChar() == '`') {
                token.text = lexQuotedName();
            } else {
                const size_t nameStart = i_;
                while (nameCharAt(i_, true, len)) {
                    advance();
                }
                if (i_ == nameStart) {
                    fail(start, "expected a parameter name after '$'");
                }
                token.text = std::string(text_.substr(nameStart, i_ - nameStart));
            }
            token.type = TokenType::PARAMETER;
            return;
        }
        case '(': return punct(token, TokenType::LPAREN, 1);
        case ')': return punct(token, TokenType::RPAREN, 1);
        case '[': return punct(token, TokenType::LBRACKET, 1);
        case ']': return punct(token, TokenType::RBRACKET, 1);
        case '{': return punct(token, TokenType::LBRACE, 1);
        case '}': return punct(token, TokenType::RBRACE, 1);
        case ',': return punct(token, TokenType::COMMA, 1);
        case ';': return punct(token, TokenType::SEMICOLON, 1);
        case ':': return n == '=' ? punct(token, TokenType::COLON_EQ, 2) : punct(token, TokenType::COLON, 1);
        case '.': return n == '.' ? punct(token, TokenType::DOTDOT, 2) : punct(token, TokenType::DOT, 1);
        case '|': return punct(token, TokenType::PIPE, 1);
        case '+': return n == '=' ? punct(token, TokenType::PLUS_EQ, 2) : punct(token, TokenType::PLUS, 1);
        case '-': return n == '>' ? punct(token, TokenType::ARROW, 2) : punct(token, TokenType::MINUS, 1);
        case '*': return punct(token, TokenType::STAR, 1);
        case '/': return punct(token, TokenType::SLASH, 1);
        case '%': return punct(token, TokenType::PERCENT, 1);
        case '^': return punct(token, TokenType::CARET, 1);
        case '&': return punct(token, TokenType::AMP, 1);
        case '=': return n == '~' ? punct(token, TokenType::REGEX_MATCH, 2) : punct(token, TokenType::EQ, 1);
        case '!': return n == '=' ? punct(token, TokenType::BANG_EQ, 2) : punct(token, TokenType::BANG, 1);
        case '<':
            if (n == '>') return punct(token, TokenType::NE, 2);
            if (n == '=') return punct(token, TokenType::LE, 2);
            if (n == '<') return punct(token, TokenType::SHIFT_LEFT, 2);
            return punct(token, TokenType::LT, 1);
        case '>':
            if (n == '=') return punct(token, TokenType::GE, 2);
            if (n == '>') return punct(token, TokenType::SHIFT_RIGHT, 2);
            return punct(token, TokenType::GT, 1);
        default: break;
        }
        // Report the whole (possibly multi-byte) character.
        uint32_t cp;
        const uint32_t charLen = decodeUtf8(text_, i_, cp);
        if (charLen == 0) {
            fail(here(), "invalid UTF-8 byte sequence");
        }
        fail(here(), "unexpected character '" + std::string(text_.substr(i_, charLen)) + "'");
    }

    std::string_view text_;
    size_t i_ = 0;
    uint32_t line_ = 1;
    uint32_t column_ = 1;
};

// Number of code points in s (assumed valid UTF-8).
size_t codePoints(std::string_view s) {
    size_t n = 0;
    for (char c : s) {
        n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
    }
    return n;
}

// Byte offset of the code point with index cpIndex in s (or s.size()).
size_t byteOffsetOfCodePoint(std::string_view s, size_t cpIndex) {
    size_t n = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) {
            if (n == cpIndex) {
                return i;
            }
            ++n;
        }
    }
    return s.size();
}

} // namespace

std::vector<Token> tokenize(std::string_view text) {
    return Lexer(text).run();
}

void throwSyntaxError(std::string_view text, SourcePos pos, const std::string& message) {
    // The line that contains pos, tabs replaced so that the caret lines up.
    size_t lineStart = std::min<size_t>(pos.offset, text.size());
    while (lineStart > 0 && text[lineStart - 1] != '\n') {
        --lineStart;
    }
    size_t lineEnd = std::min<size_t>(pos.offset, text.size());
    while (lineEnd < text.size() && text[lineEnd] != '\n' && text[lineEnd] != '\r') {
        ++lineEnd;
    }
    std::string line(text.substr(lineStart, lineEnd - lineStart));
    std::replace(line.begin(), line.end(), '\t', ' ');
    size_t caret = pos.column - 1;
    // Long lines: show a window of about 100 code points around the error.
    constexpr size_t WINDOW = 100;
    const size_t lineLength = codePoints(line);
    if (lineLength > WINDOW) {
        size_t from = caret > WINDOW / 2 ? caret - WINDOW / 2 : 0;
        from = std::min(from, lineLength - WINDOW);
        const size_t fromByte = byteOffsetOfCodePoint(line, from);
        const size_t toByte = byteOffsetOfCodePoint(line, from + WINDOW);
        std::string window = line.substr(fromByte, toByte - fromByte);
        caret -= from;
        if (from > 0) {
            window = "..." + window;
            caret += 3;
        }
        if (from + WINDOW < lineLength) {
            window += "...";
        }
        line = std::move(window);
    }
    throw ParserException("line " + std::to_string(pos.line) + ":" + std::to_string(pos.column) +
                          ": " + message + "\n" + line + "\n" + std::string(caret, ' ') + "^");
}

std::string describeToken(const Token& token) {
    switch (token.type) {
    case TokenType::END: return "end of input";
    case TokenType::STRING: return "string '" + token.text + "'";
    case TokenType::QUOTED_NAME: return "`" + token.text + "`";
    case TokenType::PARAMETER: return "'$" + token.text + "'";
    default: return "'" + token.text + "'";
    }
}

} // namespace creekdb::parser
