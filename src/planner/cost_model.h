#pragma once

// PL-12, PL-61, PL-62, PL-40: what a plan costs.
//
// Two levels, as in the guide. The logical cost (joinLogicalCost in join_order.h) counts rows: it
// is what the join enumerator minimizes and what EXPLAIN LOGICAL could show. The GPU cost prices a
// physical operator in three units: bytes its kernels move on the device, kernel launches, and
// bytes that cross into the device (storage tiers, host-side sources, spills). Time is a linear
// function of the three with coefficients per operator class, measured by benchmark/
// calibrate_cost (the table in cost_model.cpp; rerun it on other hardware).

#include <map>
#include <string>

#include "creekdb/types.h"
#include "processor/physical_operator.h"

namespace creekdb::planner {

// Coefficients of one operator class.
struct OperatorCoefficient {
    double nsPerByte = 0;    // device bytes moved
    double usPerKernel = 0;  // one kernel launch (with the host-side work around it)
};

struct CostCoefficients {
    std::map<std::string, OperatorCoefficient> perOperator;
    OperatorCoefficient other;      // operators not listed
    double transferNsPerByte = 0;   // bytes loaded into the device
};

// The calibrated table for this build.
const CostCoefficients& costCoefficients();

// Estimated bytes per row of a column of this type (strings and lists: an average length).
double typeWidth(const LogicalType& type);
double rowWidth(const processor::Schema& schema);

// Fills every operator's estimate of the tree (rows are the planner's): device bytes, kernels,
// transfer bytes (operators with a planned transfer keep it), predicted time. Returns the total
// predicted milliseconds of the plan.
double annotateCosts(processor::PhysicalOperator& root, const CostCoefficients& coefficients = costCoefficients());

// Pure function behind annotateCosts: units of one operator kind, given its rows and widths.
struct OperatorUnits {
    double bytes = 0;
    double kernels = 0;
};
OperatorUnits operatorUnits(const processor::PhysicalOperator& op);
double operatorMs(const std::string& name, double bytes, double kernels, double transferBytes,
    const CostCoefficients& coefficients = costCoefficients());

} // namespace creekdb::planner
