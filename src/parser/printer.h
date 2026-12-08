#pragma once

#include <string>

#include "parser/ast/ast.h"

namespace creekdb::parser {

// Canonical Cypher text of AST nodes: keywords upper-case, every operator application in
// parentheses (`((a + b) * 2)`), names backquoted when they are not plain words, strings in single
// quotes. Parsing the output gives back the same tree (positions aside), which the parser tests
// rely on; it also serves debugging and EXPLAIN output.
std::string toString(const Statement& statement);
std::string toString(const SingleQuery& query);
std::string toString(const Clause& clause);
std::string toString(const PatternElement& pattern);
std::string toString(const Expr& expr);

// A name as it must be written: `name` unchanged if it is a plain word that is not reserved,
// otherwise backquoted.
std::string quoteName(const std::string& name);

} // namespace creekdb::parser
