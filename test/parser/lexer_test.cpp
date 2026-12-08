#include "parser/lexer.h"

#include "parser_test_util.h"

namespace creekdb::parser::test {
namespace {

std::vector<TokenType> types(std::string_view text) {
    std::vector<TokenType> out;
    for (const Token& t : tokenize(text)) {
        out.push_back(t.type);
    }
    return out;
}

TEST(LexerTest, Punctuation) {
    using T = TokenType;
    EXPECT_EQ(types("( ) [ ] { } , ; : := . .. | + += - -> * / % ^ = =~ <> != < <= > >= << >> & !"),
              (std::vector<T>{T::LPAREN, T::RPAREN, T::LBRACKET, T::RBRACKET, T::LBRACE, T::RBRACE,
                              T::COMMA, T::SEMICOLON, T::COLON, T::COLON_EQ, T::DOT, T::DOTDOT,
                              T::PIPE, T::PLUS, T::PLUS_EQ, T::MINUS, T::ARROW, T::STAR, T::SLASH,
                              T::PERCENT, T::CARET, T::EQ, T::REGEX_MATCH, T::NE, T::BANG_EQ, T::LT,
                              T::LE, T::GT, T::GE, T::SHIFT_LEFT, T::SHIFT_RIGHT, T::AMP, T::BANG,
                              T::END}));
    // Arrows of patterns are made of single characters, so spaces may separate them.
    EXPECT_EQ(types("<--"), (std::vector<T>{T::LT, T::MINUS, T::MINUS, T::END}));
    EXPECT_EQ(types("-->"), (std::vector<T>{T::MINUS, T::ARROW, T::END}));
}

TEST(LexerTest, Numbers) {
    auto tokens = tokenize("42 0 1.5 .5 1e3 1E-2 2.5e+10 1..3");
    ASSERT_EQ(tokens.size(), 11u);
    EXPECT_EQ(tokens[0].type, TokenType::INTEGER);
    EXPECT_EQ(tokens[0].text, "42");
    EXPECT_EQ(tokens[1].type, TokenType::INTEGER);
    EXPECT_EQ(tokens[2].type, TokenType::DOUBLE);
    EXPECT_EQ(tokens[3].type, TokenType::DOUBLE);
    EXPECT_EQ(tokens[3].text, ".5");
    EXPECT_EQ(tokens[4].type, TokenType::DOUBLE);
    EXPECT_EQ(tokens[5].text, "1E-2");
    EXPECT_EQ(tokens[6].text, "2.5e+10");
    EXPECT_EQ(tokens[7].type, TokenType::INTEGER); // 1..3 is a range
    EXPECT_EQ(tokens[8].type, TokenType::DOTDOT);
    EXPECT_EQ(tokens[9].type, TokenType::INTEGER);
    EXPECT_NE(parseError("RETURN 00012").find("leading zeros"), std::string::npos);
}

TEST(LexerTest, StringsAndEscapes) {
    auto tokens = tokenize(R"('a\'b' "c\"d" 'e\\f' 'A\U0001F600' 'x\ny\tz' "it's")");
    ASSERT_EQ(tokens.size(), 7u);
    EXPECT_EQ(tokens[0].text, "a'b");
    EXPECT_EQ(tokens[1].text, "c\"d");
    EXPECT_EQ(tokens[2].text, "e\\f");
    EXPECT_EQ(tokens[3].text, "A\xF0\x9F\x98\x80");
    // Like the reference implementation: \n and \t keep the letter.
    EXPECT_EQ(tokens[4].text, "xnytz");
    EXPECT_EQ(tokens[5].text, "it's");
    EXPECT_NE(parseError(R"(RETURN 'a\db')").find("invalid escape"), std::string::npos);
    EXPECT_NE(parseError("RETURN 'abc").find("unterminated string"), std::string::npos);
    // A raw newline inside a string is kept.
    EXPECT_EQ(tokenize("'a\nb'")[0].text, "a\nb");
}

TEST(LexerTest, NamesAndParameters) {
    auto tokens = tokenize("abc _x1 `a b` `a``b` $p $1 $`odd name` 名字 $δ");
    ASSERT_EQ(tokens.size(), 10u);
    EXPECT_EQ(tokens[0].type, TokenType::WORD);
    EXPECT_EQ(tokens[2].type, TokenType::QUOTED_NAME);
    EXPECT_EQ(tokens[2].text, "a b");
    EXPECT_EQ(tokens[3].text, "a`b");
    EXPECT_EQ(tokens[4].type, TokenType::PARAMETER);
    EXPECT_EQ(tokens[4].text, "p");
    EXPECT_EQ(tokens[5].text, "1");
    EXPECT_EQ(tokens[6].text, "odd name");
    EXPECT_EQ(tokens[7].type, TokenType::WORD);
    EXPECT_EQ(tokens[7].text, "名字");
    EXPECT_EQ(tokens[8].text, "δ");
    EXPECT_NE(parseError("MATCH (a:``) RETURN *").find("cannot be empty"), std::string::npos);
    // An em dash is not part of a name.
    EXPECT_NE(parseError("RETURN 42 — 41").find("unexpected character '—'"), std::string::npos);
}

TEST(LexerTest, CommentsAndPositions) {
    auto tokens = tokenize("MATCH // comment\n  /* multi\nline */ (a)");
    ASSERT_EQ(tokens.size(), 5u);
    EXPECT_EQ(tokens[1].type, TokenType::LPAREN);
    EXPECT_EQ(tokens[1].pos.line, 3u);
    EXPECT_EQ(tokens[1].pos.column, 9u);
    EXPECT_NE(parseError("RETURN 1 /* open").find("unterminated comment"), std::string::npos);
    // Columns count code points, not bytes.
    auto utf8 = tokenize("'é' x");
    EXPECT_EQ(utf8[1].pos.column, 5u);
}

TEST(LexerTest, ErrorMessageFormat) {
    const std::string message = parseError("MATCH (a)\nWHERE a.age != 1 RETURN a");
    EXPECT_EQ(message, "Parser error: line 2:13: unknown operator '!=' (use '<>' for inequality)\n"
                       "WHERE a.age != 1 RETURN a\n"
                       "            ^");
    const std::string eof = parseError("MATCH (a");
    EXPECT_NE(eof.find("line 1:9: expected ')' to close the node pattern but found end of input"),
              std::string::npos);
}

TEST(LexerTest, LongLineSnippetIsWindowed) {
    const std::string longQuery = "RETURN " + std::string(300, ' ') + "1 +";
    const std::string message = parseError(longQuery);
    const auto firstNewline = message.find('\n');
    const auto secondNewline = message.find('\n', firstNewline + 1);
    const std::string snippet = message.substr(firstNewline + 1, secondNewline - firstNewline - 1);
    EXPECT_LE(snippet.size(), 110u);
    EXPECT_EQ(snippet.substr(0, 3), "...");
}

} // namespace
} // namespace creekdb::parser::test
