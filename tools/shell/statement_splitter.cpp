#include "statement_splitter.h"

namespace creekdb::shell {

namespace {

enum class State { NORMAL, SINGLE_QUOTE, DOUBLE_QUOTE, BACKQUOTE, LINE_COMMENT, BLOCK_COMMENT };

// Calls onSemicolon(i) for every statement-ending ';' and onCode(i) for every character that is
// neither whitespace nor inside a comment.
template <typename F, typename G> void scan(std::string_view text, F onSemicolon, G onCode) {
    State state = State::NORMAL;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        const char n = i + 1 < text.size() ? text[i + 1] : '\0';
        switch (state) {
        case State::NORMAL:
            if (c == '/' && n == '/') {
                state = State::LINE_COMMENT;
                ++i;
            } else if (c == '/' && n == '*') {
                state = State::BLOCK_COMMENT;
                ++i;
            } else {
                if (c == '\'') {
                    state = State::SINGLE_QUOTE;
                } else if (c == '"') {
                    state = State::DOUBLE_QUOTE;
                } else if (c == '`') {
                    state = State::BACKQUOTE;
                }
                if (c == ';') {
                    onSemicolon(i);
                } else if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    onCode(i);
                }
            }
            break;
        case State::SINGLE_QUOTE:
        case State::DOUBLE_QUOTE:
            onCode(i);
            if (c == '\\') {
                ++i; // the escaped character
            } else if (c == (state == State::SINGLE_QUOTE ? '\'' : '"')) {
                state = State::NORMAL;
            }
            break;
        case State::BACKQUOTE:
            onCode(i);
            if (c == '`') {
                if (n == '`') {
                    ++i; // `` inside a quoted name
                } else {
                    state = State::NORMAL;
                }
            }
            break;
        case State::LINE_COMMENT:
            if (c == '\n') {
                state = State::NORMAL;
            }
            break;
        case State::BLOCK_COMMENT:
            if (c == '*' && n == '/') {
                state = State::NORMAL;
                ++i;
            }
            break;
        }
    }
}

} // namespace

SplitResult splitStatements(std::string_view text) {
    SplitResult result;
    size_t start = 0;
    bool hasCode = false;
    scan(
        text,
        [&](size_t i) {
            if (hasCode) {
                result.statements.emplace_back(text.substr(start, i + 1 - start));
            }
            start = i + 1;
            hasCode = false;
        },
        [&](size_t) { hasCode = true; });
    result.rest = std::string(text.substr(start));
    return result;
}

bool isBlank(std::string_view text) {
    bool code = false;
    scan(text, [](size_t) {}, [&](size_t) { code = true; });
    return !code;
}

} // namespace creekdb::shell
