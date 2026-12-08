#pragma once

// Aggregates (FN-AGG, EXP-16) on the GPU, for the query engine's hash aggregate.
//
// The binder creates AGGREGATE placeholders with expr::aggregate(name, args, distinct); the planner
// evaluates each aggregate's argument per input chunk and hands (AGGREGATE node, argument column)
// pairs to one of the entry points below. NULL arguments are ignored (COUNT(*) counts rows).
//
// One shot (whole input in memory):
//   auto r = groupByAggregate(keys, {{aggExpr.get(), argColumn}, {countStar.get(), {}}});
//   // r.keys: one row per group (NULL keys form a group); r.values[i]: aggregate i per group
//   auto totals = reduceAggregates({{aggExpr.get(), argColumn}}, numRows);  // 1-row columns
//
// Two phase (streaming / spilling): partial states per chunk, concatenated and merged by key, then
// finalized. A state is a fixed list of columns per aggregate (stateTypes()).
//   auto p1 = partialAggregate(keys1, inputs1);  auto p2 = partialAggregate(keys2, inputs2);
//   auto all = concatenatePartials({&p1, &p2});    auto merged = mergePartials(all, aggs);
//   auto result = finalizeAggregates(std::move(merged), aggs);
//
// Result types: COUNT / COUNT(*) INT64; SUM of integers INT64 (exact, OverflowException beyond
// INT64), SUM of FLOAT / DOUBLE DOUBLE; AVG DOUBLE; MIN / MAX the argument's type; COLLECT a LIST
// of the argument type, NULL for a group without non-NULL values (as the reference).

#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include "expression/expr.h"

namespace creekdb {

// Aggregates of other modules (e.g. temporal's period aggregates) derive from AggregateImpl and
// register an AggregateFunction with `impl` set:
//   registry.addAggregate({"COALESCE_PERIODS", {TypeID::PERIOD}, TypeID::ANY, bindResult,
//                          std::make_shared<MyAggregate>()});
// The framework groups the rows (built-in and custom aggregates of one GROUP BY are computed
// together and aligned) and hands each custom aggregate its argument with the rows of a group
// contiguous: group g is rows [offsets[g], offsets[g + 1]) (offsets: INT32 device column with
// numGroups + 1 entries). For DISTINCT the framework removes duplicate (keys, argument) rows first.
// States are arbitrary columns with one row per group; they are concatenated across chunks and
// merged by key in the two-phase API.
class AggregateImpl {
public:
    virtual ~AggregateImpl() = default;
    // Phase 1: the states of every group.
    virtual std::vector<std::unique_ptr<cudf::column>> partial(const Expr& aggregate,
        cudf::column_view argument, cudf::column_view offsets) const = 0;
    // Phase 2: combine state rows of the same group (rows of a group contiguous as above).
    virtual std::vector<std::unique_ptr<cudf::column>> merge(const Expr& aggregate,
        const std::vector<cudf::column_view>& states, cudf::column_view offsets) const = 0;
    // States -> one result row per group, of type aggregate.type.
    virtual std::unique_ptr<cudf::column> finalize(const Expr& aggregate,
        std::vector<std::unique_ptr<cudf::column>> states) const = 0;
};

struct AggregateInput {
    const Expr* aggregate;      // an AGGREGATE node
    cudf::column_view argument; // its evaluated argument; ignored for COUNT(*)
    // INT64, no NULLs: each row stands for that many identical rows; empty column_view = one each.
    // partialAggregate only, and only COUNT(*), COUNT, MIN, MAX and DISTINCT aggregates honour it
    // (the engine repeats rows for the others).
    cudf::column_view weights = {};
};

struct GroupedAggregates {
    std::unique_ptr<cudf::table> keys;                  // one row per group
    std::vector<std::unique_ptr<cudf::column>> values; // one column per aggregate
};

GroupedAggregates groupByAggregate(cudf::table_view keys, const std::vector<AggregateInput>& inputs);
// Aggregates over all `numRows` rows: one 1-row column per aggregate (COUNT 0, others NULL when
// there are no rows).
std::vector<std::unique_ptr<cudf::column>> reduceAggregates(const std::vector<AggregateInput>& inputs,
    cudf::size_type numRows);

struct PartialAggregates {
    std::unique_ptr<cudf::table> keys;
    // states[i]: the state columns of aggregate i, one row per group
    std::vector<std::vector<std::unique_ptr<cudf::column>>> states;
};

// `keysConstant`: all rows have the same key (an aggregate without GROUP BY).
PartialAggregates partialAggregate(cudf::table_view keys, const std::vector<AggregateInput>& inputs,
    bool keysConstant = false);
// Row-wise concatenation of partials (same aggregates, same key types).
PartialAggregates concatenatePartials(const std::vector<const PartialAggregates*>& parts);
// Combines rows with equal keys.
PartialAggregates mergePartials(const PartialAggregates& partial,
    const std::vector<const Expr*>& aggregates);
GroupedAggregates finalizeAggregates(PartialAggregates partial,
    const std::vector<const Expr*>& aggregates);

} // namespace creekdb
