#pragma once

#include <memory>

#include "binder/binder.h"
#include "binder/bound_statement.h"
#include "creekdb/creekdb.h"
#include "main/query_result_impl.h"
#include "storage/delta_store.h"

// CW-01 (guide/14, SPEC_DECISIONS CW1..): small write statements run on the CPU against the host delta
// (storage/delta_store.h) instead of planning GPU operators. Not a second engine: only point writes
// qualify, and anything else is planned for the GPU as before.
//
// What qualifies: an auto-commit statement of one query part made of
//   MATCH clauses of node patterns, one table each, every node fixed by its primary key equal to a constant
//   or parameter (more conditions over the matched nodes are allowed);
//   CREATE of nodes and of rels (MANY_MANY rel tables) between matched or created nodes;
//   SET of node properties; DELETE / DETACH DELETE of nodes of tables no rel table references (last);
//   MERGE (n:T {pk: value}) with ON CREATE / ON MATCH SET;
//   RETURN of expressions (no aggregation, ORDER BY, SKIP or LIMIT);
// over plain tables (no temporal features, a single-column key, columns of the types storage/host_pack.h
// packs, constraints whose checks the CPU evaluates), with expressions of literals, parameters, properties,
// arithmetic, comparisons, boolean logic, IS NULL and numeric casts, touching fewer than `threshold` rows.
// The semantics, error messages and constraint checks (I4) are those of the GPU path.
namespace creekdb::main {

struct CpuWritePlan;

// The CPU plan of a bound statement, or nullptr (the reason is logged at debug level, category "cpuwrite").
std::shared_ptr<const CpuWritePlan> planCpuWrite(const binder::BoundStatement& bound, const catalog::Catalog& catalog,
    const binder::BindOptions& options, int64_t threshold);

// Runs the plan in `txn`, checks the constraints and commits. Throws as the GPU path does for the same
// statement; a write-write conflict is a TransactionException ending in "Retry the transaction."
std::unique_ptr<QueryResultImpl> runCpuWrite(const CpuWritePlan& plan, storage::CpuTransaction& txn,
    const Parameters& parameters);

} // namespace creekdb::main
