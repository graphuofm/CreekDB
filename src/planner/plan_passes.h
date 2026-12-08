#pragma once

// Passes over the physical plan after the planner built it.

#include "planner/planner.h"

namespace creekdb::planner {

// Runs every pass; may replace the root.
//
// PL-60 / CFG-32: device placement. There is no CPU engine (ARCHITECTURE §4): the only work the
// control plane does for a query is what needs no row processing: constants, catalog functions and
// counts from the statistics. device_placement = AUTO answers those on the host; GPU runs them
// through the GPU operators too; CPU cannot be set.
void runPlanPasses(processor::OperatorPtr& root, const PlanOptions& options);

} // namespace creekdb::planner
