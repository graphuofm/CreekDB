#pragma once

// The bound TEMPORAL part of a variable-length relationship pattern (guide/07 CY-T3, guide/10 TP;
// owner: temporal):
//   MATCH (a)-[e:Transfer* TEMPORAL EARLIEST FROM $t0 DEADLINE $d 1..4]->(b)
// The planner computes every parameter expression into its column for each input row, then a
// TemporalExtend operator (temporal/temporal_extend.h) answers all input rows as one batch.

#include <string>
#include <string_view>
#include <vector>

#include "expression/expr.h"
#include "creekdb/types.h"

namespace creekdb::binder {

enum class TemporalPathMode : uint8_t {
    REACH,     // every time-respecting path (TP-01)
    EARLIEST,  // earliest arrival per destination (TP-02)
    LATEST,    // latest departure arriving before BY (TP-03)
    FASTEST,   // least arrival - departure (TP-04)
    SHORTEST,  // fewest hops (TP-05)
    WSHORTEST, // least total weight (TP-06)
    INTERVAL,  // interval availability (TP-07)
};

struct TemporalPathInfo {
    TemporalPathMode mode = TemporalPathMode::REACH;
    bool nonStrict = false;
    // EVENT TIME of the rel tables (all modes but INTERVAL) and its type.
    std::string timeProperty;
    LogicalType timeType;
    // INTERVAL: the rel tables' VALID TIME columns; DURATION as a rel property ("" = parameter or 0).
    std::string validFrom, validTo, durationProperty;
    std::string weightProperty; // WSHORTEST(prop)
    // Per-row parameters: from, by, deadline, wait, within, duration.
    struct Param {
        std::string name;
        ExprPtr expr;
        std::string column;
    };
    std::vector<Param> params;
    // Output columns besides the destination and the length ("" when the mode has none).
    std::string arrivalColumn, departureColumn, travelColumn, costColumn;

    const Param* param(std::string_view name) const {
        for (const auto& p : params) {
            if (p.name == name) {
                return &p;
            }
        }
        return nullptr;
    }
};

} // namespace creekdb::binder
