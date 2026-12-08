#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Common pieces of the AST produced by creekdb::parser::parse() (src/parser/parser.h).
//
// Conventions for every AST header:
//   - nodes are plain structs; children are owned through std::unique_ptr or held by value;
//   - every node records where it starts in the parsed text (SourcePos);
//   - names (variables, labels, tables, properties) are kept exactly as written, with backquotes
//     removed; keywords are not kept as text, they become enums or flags;
//   - optional parts are empty strings, empty vectors or null pointers.
namespace creekdb::parser {

// Where a node starts in the text passed to parse(). `offset` is a byte offset into that text;
// `line` and `column` are 1-based, and `column` counts Unicode code points.
struct SourcePos {
    uint32_t offset = 0;
    uint32_t line = 1;
    uint32_t column = 1;
};

struct Expr;
using ExprPtr = std::unique_ptr<Expr>;

// `key: value` inside a map literal or a node / relationship property map.
struct MapEntry {
    SourcePos pos;
    std::string key;
    ExprPtr value;
};

// `name = value` (or `name value`) inside the option list of COPY, LOAD FROM, EXPORT DATABASE,
// ATTACH: `(HEADER = true, DELIM = '|')`. `name` is kept as written; the value is an expression
// (normally a literal; a bare word such as `dbtype duckdb` arrives as a VariableExpr). An option
// written without a value, `(header)`, gets the literal `true`.
struct Option {
    SourcePos pos;
    std::string name;
    ExprPtr value;
};

} // namespace creekdb::parser
