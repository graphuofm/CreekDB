#pragma once

#include <memory>
#include <string_view>
#include <vector>

#include "parser/ast/ast.h"

namespace creekdb::parser {

// Parses Cypher text (guide/07 dialect plus the temporal syntax of guide/10 and guide/01) into one
// Statement per ';'-separated statement. Empty statements are skipped, so whitespace-only text
// gives an empty vector. Keywords are case-insensitive; names keep their case.
//
// Throws creekdb::ParserException on the first syntax error. Its message has the form
//   Parser error: line 1:23: expected an expression but found ')'
//   MATCH (a) WHERE a.age > ) RETURN a
//                         ^
//
// Every statement of the reference implementation's test corpus that it accepts parses, and the
// statements it rejects as syntax errors are rejected (test/parser/corpus_test.cpp); operator
// precedence was compared with it on random expressions. Beyond the reference, the parser accepts
// (the binder decides what to support; guide/07 CY-82 lists REMOVE as unsupported):
//   - the guide/10 temporal syntax and typed literals (TIMESTAMP '...'), * WALK, DROP MACRO / TYPE
//   - list comprehensions [x IN l WHERE p | e] and pattern comprehensions [(a)-->(b) | e]
//   - REMOVE, SET n += map, SET n = map, SET n:Label, unary +
//   - chained predicates (a STARTS WITH b IS NULL), subscripts before predicates (l[1] IS NULL)
//   - ATTACH without an option list
//   - COUNT { MATCH ... RETURN DISTINCT items } (guide/07 CY-20)
//   - VALUE { query }, COLLECT { query }, WITH name AS { query } (guide/12 RL-01..RL-03)
//   - f(...) OVER (PARTITION BY ... ORDER BY ... frame), window functions (RL-04..RL-07), WINDOW w AS (...)
//   - label expressions :A&B, :!A, :%, NULLS FIRST / LAST, INTERSECT, EXCEPT, FOREACH, CALL { }, quantified path patterns (guide/13)
std::vector<std::unique_ptr<Statement>> parse(std::string_view text);

// Words that cannot be used as unquoted names (variables, labels, properties, tables, ...). The
// list is the reference implementation's; write `order` with backquotes to use it as a name.
bool isReservedWord(std::string_view word);

} // namespace creekdb::parser
