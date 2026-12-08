#pragma once

#include <gtest/gtest.h>

#include <string>
#include <string_view>

#include "creekdb/exception.h"
#include "parser/parser.h"
#include "parser/printer.h"

namespace creekdb::parser::test {

// Parses exactly one statement and returns its canonical text. Also checks that the canonical text
// parses back to the same canonical text (the printer is the tests' window on the AST).
inline std::string canon(std::string_view text) {
    auto statements = parse(text);
    if (statements.size() != 1) {
        ADD_FAILURE() << "expected one statement, got " << statements.size() << " for: " << text;
        return "";
    }
    std::string printed = toString(*statements[0]);
    try {
        auto again = parse(printed);
        EXPECT_EQ(again.size(), 1u);
        if (!again.empty()) {
            EXPECT_EQ(toString(*again[0]), printed) << "round trip of: " << text;
        }
    } catch (const ParserException& e) {
        ADD_FAILURE() << "canonical text does not parse: " << printed << "\n" << e.what();
    }
    return printed;
}

// The canonical text of the single expression in `RETURN <text>`.
inline std::string expr(std::string_view text) {
    const std::string query = "RETURN " + std::string(text);
    auto statements = parse(query);
    const auto& ret = statements.at(0)->as<QueryStatement>().parts.at(0).clauses.at(0)->as<ReturnClause>();
    EXPECT_EQ(ret.body.items.size(), 1u);
    canon(query); // round trip
    return toString(*ret.body.items.at(0).expr);
}

// The message of the ParserException thrown for `text`, or "<no error>".
inline std::string parseError(std::string_view text) {
    try {
        parse(text);
    } catch (const ParserException& e) {
        return e.what();
    }
    return "<no error>";
}

// First statement of `text`, downcast.
template <typename T> std::unique_ptr<T> first(std::string_view text) {
    auto statements = parse(text);
    EXPECT_EQ(statements.size(), 1u);
    auto* raw = &statements.at(0)->as<T>();
    statements[0].release();
    return std::unique_ptr<T>(raw);
}

} // namespace creekdb::parser::test
