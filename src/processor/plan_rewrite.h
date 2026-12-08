#pragma once

#include <vector>

#include "processor/physical_operator.h"

namespace creekdb::processor {

struct RewriteOptions {
    bool intersect = true; // OP-09: cycles closed by intersecting adjacency lists
    int streams = 1;       // EE-21: CUDA streams for pipelines ending in a scan
    bool semiMasks = true; // OP-10: enable_semi_mask (the planner decides, PL-25)
    std::vector<int> devices; // EE-24: GPUs those streams run on, the database's own first
};

// Passes over a finished physical plan, in order: chains of extends that close a cycle into
// Intersect (OP-09), predicates into scans (OP-01), semi-masks from hash-join build sides to the
// probe side's scans and extends (OP-10), Flatten where a reader of flat chunks starts (OP-07).
OperatorPtr rewritePlan(OperatorPtr root, const RewriteOptions& options = {});

} // namespace creekdb::processor
