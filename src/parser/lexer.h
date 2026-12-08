#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "parser/ast/node.h"

namespace creekdb::parser {

enum class TokenType : uint8_t {
    END,         // end of input
    WORD,        // unquoted identifier or keyword (keywords are recognised by the parser)
    QUOTED_NAME, // `name` (text: without the backquotes)
    INTEGER,     // 42 (text: as written)
    DOUBLE,      // 1.5, .5, 1e3 (text: as written)
    STRING,      // 'abc' or "abc" (text: decoded)
    PARAMETER,   // $name or $1 (text: the name)
    LPAREN,      // (
    RPAREN,      // )
    LBRACKET,    // [
    RBRACKET,    // ]
    LBRACE,      // {
    RBRACE,      // }
    COMMA,       // ,
    SEMICOLON,   // ;
    COLON,       // :
    COLON_EQ,    // :=
    DOT,         // .
    DOTDOT,      // ..
    PIPE,        // |
    PLUS,        // +
    PLUS_EQ,     // +=
    MINUS,       // -
    ARROW,       // ->
    STAR,        // *
    SLASH,       // /
    PERCENT,     // %
    CARET,       // ^
    EQ,          // =
    REGEX_MATCH, // =~
    NE,          // <>
    BANG_EQ,     // != (not an operator; lexed so that the error can say so)
    LT,          // <
    LE,          // <=
    GT,          // >
    GE,          // >=
    SHIFT_LEFT,  // <<
    SHIFT_RIGHT, // >>
    AMP,         // &
    BANG,        // !
};

struct Token {
    TokenType type = TokenType::END;
    std::string text;
    SourcePos pos;
    uint32_t end = 0; // byte offset just past the token
};

// Splits `text` into tokens; the last token is END. Whitespace and comments (// to end of line,
// /* ... */) separate tokens. Throws ParserException on a malformed token.
std::vector<Token> tokenize(std::string_view text);

// Throws ParserException("line L:C: <message>" followed by the offending line of `text` and a
// caret under column C).
[[noreturn]] void throwSyntaxError(std::string_view text, SourcePos pos, const std::string& message);

// Human-readable description of a token for error messages: 'MATCH', end of input, ...
std::string describeToken(const Token& token);

} // namespace creekdb::parser
