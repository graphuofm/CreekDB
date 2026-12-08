#include "planner/cost_model.h"

namespace creekdb::planner {

// Measured by benchmark/calibrate_cost on the RTX A5000 (sm_86), libcudf 26.10, after the small-query
// work removed most stream waits (2026-11-03). The tool fits PROFILE's per-operator times, and PROFILE
// waits for the device at each operator, so these describe an operator timed alone.
const CostCoefficients& costCoefficients() {
    static const CostCoefficients table = [] {
        CostCoefficients c;
        c.other = {0.01, 30};
        c.transferNsPerByte = 8.9;
        c.perOperator = {
            {"Distinct", {0.0208, 152}},
            {"Extend", {0.005, 35}},
            {"Filter", {0.0004, 16}},
            {"Flatten", {0.0001, 14}},
            {"GatherProperties", {0.0475, 102}},
            {"HashAggregate", {0.0591, 40}},
            {"HashJoin", {0.0137, 91}},
            {"HostToDevice", {0, 42}},
            {"Intersect", {0.001, 158}},
            {"Limit", {0, 0}},
            {"OrderBy", {0.1049, 83}},
            {"PrimaryKeyLookup", {0.011, 70}},
            {"Projection", {0, 47}},
            {"RecursiveExtend", {0.05, 55}},
            {"ScanTable", {0.0005, 145}},
            {"SemiMasker", {0.002, 20}},
            {"SharedScan", {0, 0}},
            {"SingleRow", {0, 0}},
            {"TopK", {0.0006, 67}},
            {"Unwind", {13, 2165}},
        };
        return c;
    }();
    return table;
}

} // namespace creekdb::planner
