#pragma once

// PL-16: plans of statements that are not queries, for EXPLAIN and PROFILE. Queries (updates
// included) are operator trees (planner.h); the others run on the host or through storage in one
// step, except COPY into a rel table, which also partitions: it builds the CSR and CSC grouped by
// FROM and TO node right away, so the first query after a load does not pay for them.

#include <string>

#include "binder/bound_statement.h"
#include "catalog/catalog.h"

namespace creekdb::planner {

// What PROFILE measured of a statement.
struct StatementProfile {
    uint64_t rows = 0;
    double ms = 0;
    double partitionMs = 0;
    uint64_t moved = 0;
};

// EXPLAIN / PROFILE text of COPY FROM: its steps with estimates; `queryPlan` is the plan of the
// COPY FROM (query) source; `profile` adds what was measured.
std::string copyPlanText(const binder::BoundCopyFrom& copy, const catalog::Catalog& catalog, bool logical,
    const std::string& queryPlan, const StatementProfile* profile);

// One line for statements without a plan of their own (DDL, settings, ...), and the same above the
// plan of their query (COPY TO, CREATE TABLE ... AS).
std::string statementPlanText(const std::string& name, const std::string& details, const char* device, bool logical,
    const std::string& queryPlan, const StatementProfile* profile);

} // namespace creekdb::planner
