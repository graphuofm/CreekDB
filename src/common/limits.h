#pragma once

// Structural limits of one statement or one input value (security review 2026-11-17, M-7 .. M-10).
// Every recursive walk in the engine (parser, binder, planner, evaluator, type-name and nested-text
// parsers) recurses over a structure bounded by these numbers, so hostile text gets an error and
// never a stack overflow. The parser enforces the statement limits; the others enforce their own
// input's. checkStack() is the second line of defence for threads with a small stack.

#include <cstddef>

namespace creekdb::limits {

// Syntactic nesting: brackets, parentheses, subqueries, CASE, type names such as LIST(LIST(...)),
// nested values in text ([[[...]]]), macro expansion.
inline constexpr size_t MAX_NESTING_DEPTH = 256;

// Depth of one expression tree, including left-deep chains built without nesting
// (1 + 1 + 1 ..., a OR b OR ..., a.b.c ..., x[0][0] ...). Generated queries have chains of
// thousands of terms; the recursions over them overflowed an 8 MiB stack from about 11,400. On a
// thread with a smaller stack checkStack() turns a chain that does not fit into an error.
inline constexpr size_t MAX_EXPRESSION_DEPTH = 8000;

// Clauses plus relationship hops of one query (the parts of a UNION count separately): the depth
// of the operator tree planned for it.
inline constexpr size_t MAX_QUERY_CHAIN = 4000;

// Macros expanding inside macros (M-10); a macro that reaches itself hits this.
inline constexpr size_t MAX_MACRO_DEPTH = 32;

// Nodes a statement may grow to through macro expansion (M-10).
inline constexpr size_t MAX_EXPANDED_NODES = 100000;

// Nesting of a value type guessed from file content (M-9); deeper cells are read as STRING.
inline constexpr size_t MAX_SNIFFED_NESTING = 32;

// Iteration-count arguments of graph and temporal table functions (G-5): maxIterations,
// max_iterations, maxPhases, runs.
inline constexpr long long MAX_ALGORITHM_ITERATIONS = 100000;

// Throws a RuntimeException ("... nested too deeply") when less than 256 KiB of this thread's stack
// is left. Cheap (one comparison after the first call on a thread).
void checkStack(const char* what);

} // namespace creekdb::limits
