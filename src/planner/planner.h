#pragma once

#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "binder/bound_statement.h"
#include "processor/graph_reader.h"
#include "processor/physical_operator.h"

namespace creekdb::planner {

// CY-91, CALL { } IN TRANSACTIONS: the connection runs such a statement in steps, each with a plan of its
// own: the rows up to the call, the call over one batch of them, what follows over all the batches' rows.
enum class CallStage : uint8_t { WHOLE, BEFORE_CALL, CALL_BATCH, AFTER_CALL };

struct PlanOptions {
    CallStage callStage = CallStage::WHOLE;
    std::shared_ptr<const cudf::table> callRows; // CALL_BATCH, AFTER_CALL: the rows they start from
    processor::Schema callSchema;
    // What the plan reads; used for estimates and adjacency at plan time. May be null for queries
    // that read no table.
    const processor::GraphReader* reader = nullptr;
    // Single execution: parameter values (SKIP / LIMIT read them at plan time).
    const std::unordered_map<std::string, Value>* parameters = nullptr;
    // Cross-query batching (PL-51): the parameter table, with BATCH_COLUMN (INT64 0..N-1) and one
    // column "$name" per parameter. It becomes the outermost input of the plan; parameters are
    // read from its columns; the result starts with BATCH_COLUMN.
    std::shared_ptr<const cudf::table> parameterTable;
    processor::Schema parameterSchema;
    int64_t batchSize = 0;
    bool batched() const { return batchSize > 0; }
    bool optimize = true; // enable_plan_optimizer (PL-31)
    bool semiMasks = true; // enable_semi_mask (PL-25)
    // gpu_memory_limit (PL-65): bytes a blocking operator may hold; 0 = a quarter of what is free.
    int64_t memoryBudget = 0;
    // device_placement (PL-60): AUTO or GPU; see plan_passes.h.
    std::string placement = "AUTO";
    bool intersect = true; // enable_wcoj (OP-09)
    int streams = 1;       // gpu_streams (EE-21)
    std::vector<int> devices; // gpu_devices (EE-24)
    bool zoneMaps = true; // enable_zone_map (CFG-05)
    // CFG-10: recursive_pattern_factor / 100 multiplies the rows a recursive pattern is estimated
    // to produce; sparse_frontier_threshold: see graph::RecursiveOptions::denseFromVertices.
    double recursiveFactor = 1.0;
    int64_t sparseFrontierThreshold = 0;
};

// KERN-O6: a range estimate that read a parameter's value: the column's shape at planning
// (per table: min, max, non-NULL rows) and the interval's bounds, so that another execution's values can be
// put in an estimate class without planning. Classes split the fraction of rows at 1% and 10%: 10% is where
// chooseIndex stops taking a sorted index for a range. Few classes, and hysteresis: a plan stays while the
// fraction is within a factor of 2 of its class (`holds`), so values moving around a boundary keep it.
struct ParameterEstimate {
    struct Bound {
        std::string parameter; // empty: `value` is a constant
        double value = 0;
        bool upper = false; // column <(=) bound; else column >(=) bound
    };
    struct Part {
        double min = 0, max = 0, nonNull = 0;
    };
    std::vector<Bound> bounds;
    std::vector<Part> parts;
    double total = 0; // rows of the column's tables
    int planned = 0;  // class of the planning execution's values
    // The fraction of rows for these values; none when a parameter is missing or not a number.
    std::optional<double> fractionOf(const std::unordered_map<std::string, Value>& parameters) const;
    // A batch: the mean fraction over (up to 256 of) its sets, those with numbers; none if none.
    std::optional<double> fractionOf(const std::vector<std::unordered_map<std::string, Value>>& sets) const;
    // Whether a plan made for class `planned` stays for this fraction (hysteresis: its class widened by 2x).
    bool holds(std::optional<double> fraction) const;
};
int estimateClass(std::optional<double> fraction); // -1 for none

// A physical plan: the root operator and the result columns it produces (root schema order).
struct Plan {
    processor::OperatorPtr root;
    std::vector<std::string> names; // user-visible names of the root's columns
    std::vector<LogicalType> types;
    // OPS-05: the plan holds parameter values (SKIP / LIMIT counts): it is right for these values only.
    bool readsParameterValues = false;
    // KERN-O6: estimates that read parameter values. The plan is right for any values but was
    // chosen for the classes these fell in; a cached plan is planned again when another execution's
    // values fall clearly in another class of any of them (ParameterEstimate::holds, PlanCache::take).
    std::vector<ParameterEstimate> parameterEstimates;
};

// PL-10..PL-27, PL-51: turns a bound query into a tree of GPU operators. Joins are ordered
// greedily from the most selective node pattern; predicates are applied as soon as their columns
// exist; only the properties the query reads are scanned; ORDER BY + LIMIT becomes top-k.
// Every operator gets a row estimate (for EXPLAIN and the ledger's cardinality check).
Plan planQuery(const binder::BoundQuery& query, const PlanOptions& options);

// Plans and runs a read-only query inside an execution (LOAD FROM (query), PROJECT_GRAPH_CYPHER),
// against the execution's data. The chunk has the plan's user-visible names and types.
Chunk runQuery(const binder::BoundQuery& query, processor::ExecContext& ctx);

} // namespace creekdb::planner
