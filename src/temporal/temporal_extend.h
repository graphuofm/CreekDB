#pragma once

// TEMPORAL variable-length relationship patterns as a physical operator (guide/07 CY-T3, guide/10
// TP-01..TP-07): for every input row (source node in srcColumn, per-row parameters in their
// columns) the answer of one temporal path query, all input rows run as one batch on the GPU
// (column q of the frontier = input row). Output: the input row repeated once per result, the
// destination's INTERNAL_ID, the path length and the mode's time columns.

#include <map>
#include <string>
#include <vector>

#include "binder/temporal_path.h"
#include "catalog/catalog.h"
#include "processor/physical_operator.h"
#include "temporal/temporal_paths.h"
#include "temporal/time_rule.h"

namespace creekdb::temporal {

struct TemporalExtendSpec {
    binder::TemporalPathMode mode = binder::TemporalPathMode::REACH;
    std::vector<std::string> nodeTables;
    std::vector<std::string> relTables;
    std::string timeProperty;   // EVENT TIME (all modes but INTERVAL)
    std::string weightProperty; // WSHORTEST
    std::string validFrom, validTo, durationProperty; // INTERVAL
    LogicalType timeType;
    PathDirection dir = PathDirection::OUT;
    bool strict = true;
    int64_t lower = 1;
    int64_t upper = 1;
    PathSemantics semantics = PathSemantics::WALK;
    std::string srcColumn, dstColumn, lengthColumn;
    std::map<std::string, std::string> paramColumns; // from, by, deadline, wait, within, duration
    std::string arrivalColumn, departureColumn, travelColumn, costColumn;
    // REACH, when the path's value is used: intermediate nodes and rels as LISTs of INTERNAL_IDs.
    std::string nodesColumn, relsColumn;
    std::vector<catalog::table_id_t> dstTables; // destinations must be in these node tables
};

class TemporalExtend final : public processor::PhysicalOperator {
public:
    TemporalExtend(processor::OperatorPtr child, TemporalExtendSpec spec);
    std::string name() const override { return "TemporalExtend"; }
    std::string details() const override;

protected:
    void openImpl(processor::ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;

private:
    TemporalExtendSpec spec_;
    bool done_ = false;
};

} // namespace creekdb::temporal
