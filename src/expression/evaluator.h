#pragma once

#include <optional>

// GPU evaluation of bound expressions over a batch of rows.
//
//   EvalContext ctx;                       // one per query execution (per parameter set)
//   ctx.parameters = &params;
//   auto mask = evaluate(*predicate, chunk, ctx);   // BOOL8 column, one row per input row
//
// Semantics: NULL propagates through functions unless a function says otherwise; AND / OR / XOR /
// NOT use three-valued logic; every branch of CASE and both sides of AND / OR are evaluated on all
// rows (as the reference does), so e.g. CASE WHEN x <> 0 THEN 1 / x END still fails on x = 0.
// Runtime errors (overflow, division by zero, failed casts, ERROR()) throw creekdb::Exception
// subclasses after the offending kernel.

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>

#include "common/cudf_types.h"
#include "expression/expr.h"
#include "expression/function_registry.h"
#include "creekdb/value.h"

namespace creekdb {

// Sequences for NEXTVAL / CURRVAL (FN-SEQ), provided by the engine (storage owns sequences).
struct SequenceRange {
    int64_t start;     // first value handed out
    int64_t increment; // step between values
    int64_t minValue;
    int64_t maxValue;
    bool cycle; // after maxValue (minValue for negative steps) continue at the other end
};

class SequenceSource {
public:
    virtual ~SequenceSource() = default;
    // Reserves `count` values of sequence `name` in the current transaction and advances the
    // sequence past them; the evaluator assigns them to rows in order on the GPU. Throws
    // CatalogException for an unknown sequence.
    virtual SequenceRange reserve(const std::string& name, int64_t count) = 0;
    // Value most recently handed out by NEXTVAL in this session. Throws if there is none.
    virtual int64_t current(const std::string& name) = 0;
};

struct EvalContext {
    // Values of $parameters by name (without '$'). PARAMETER nodes not found here are an error.
    const std::unordered_map<std::string, Value>* parameters = nullptr;

    // disable_map_key_check = false (CFG-11): MAP(keys, values) fails on a repeated key.
    bool checkMapKeys = false;

    // Counter-based RNG (guide/01 §9): RANDOM() on row r is a pure function of
    // (rngSeed, q, rowOffset + r, call site), independent of batch composition and thread order.
    uint64_t rngSeed = 0;
    // Column of the input holding the query number q of cross-query batching; -1 = single query
    // (q = 0).
    int32_t queryColumn = -1;
    // Rows of the same operator's input that came before this chunk (keeps RANDOM() stable when a
    // stream is cut into chunks differently).
    int64_t rowOffset = 0;
    // SETSEED(x) stores the new seed here (the engine copies it back to the session).
    uint64_t* sessionSeed = nullptr;

    // CURRENT_TIMESTAMP / CURRENT_DATE: fixed once per query (microseconds since the epoch, UTC).
    int64_t queryTimestamp = 0;

    // Label of every node / rel table by table id (the high 16 bits of an internal id), for
    // START_NODE / END_NODE. Labels of unknown tables are NULL.
    const std::vector<std::string>* tableNames = nullptr;

    // NEXTVAL / CURRVAL.
    SequenceSource* sequences = nullptr;

    // EE-12: row-operators an expression shape has to process before it is compiled into one kernel
    // (see fusion.h); 0 = compile at first use, negative = never fuse.
    int64_t jitThreshold = -1;

    // temporal hook: the transaction's processor::GraphReader, for functions that read other rows
    // of a table (HISTORY, VALUE_AT, ...); nullptr outside a transaction.
    const void* reader = nullptr;

    // Other modules' functions: the processor::ExecContext of this execution (reader, transaction,
    // settings...); nullptr outside an execution (constant folding, unit tests). Reach what you need
    // through it instead of adding a field to this struct.
    void* execution = nullptr;

    // Internal: values of lambda variables while a list function evaluates its lambda.
    std::unordered_map<uint32_t, cudf::column_view> lambdaValues;
    // Internal: > 0 while a subtree runs node by node on behalf of the fusion code.
    int jitBlocked = 0;
};

// Evaluates `e` on every row of `input`. The result has input.numRows() rows and the cuDF layout of
// e.type (see toCudfType).
std::unique_ptr<cudf::column> evaluate(const Expr& e, const Chunk& input, EvalContext& ctx);
// Same on a bare table; `numRows` matters when the table has no columns (RETURN 1 + 1).
std::unique_ptr<cudf::column> evaluate(const Expr& e, cudf::table_view input,
    cudf::size_type numRows, EvalContext& ctx);
// Same, but constants stay constants and column references are not copied: the result is either a
// constant Operand or a column of numRows rows (possibly a view into `input`).
Operand evaluateOperand(const Expr& e, cudf::table_view input, cudf::size_type numRows,
    EvalContext& ctx);

// Evaluates a constant expression (Expr::isConstant()) to a host Value.
Value evaluateConstant(const Expr& e, EvalContext& ctx);
// Replaces every maximal constant subtree by a LITERAL. Subtrees whose evaluation fails or that are
// too big for a host Value are kept as they are (computed on the device at run time).
ExprPtr foldConstants(const ExprPtr& e);
// Elements of a constant list expression that foldConstants left unfolded; nullopt if it is not one.
std::optional<int64_t> constantListLength(const ExprPtr& e);

} // namespace creekdb
