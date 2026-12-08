#pragma once

// TE-01 for rels reached through an adjacency list: an extend that tests the rel's valid time while it
// expands. The rel's two time columns are read in CSR order (Transaction::validTimesInCsrOrder, cached
// with the table version), so a candidate edge is judged in the expand kernel: no rel row is gathered
// and no filter runs above it. MVCC visibility is the topology's: it holds the rels of this version.

#include <memory>
#include <string>
#include <vector>

#include "processor/operator/extend.h"
#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::temporal {

enum class ValidTimeCheck : uint8_t {
    AT,       // vf <= t AND (vt IS NULL OR t < vt); arg: a time
    OVERLAPS, // PERIOD(vf, vt) OVERLAPS arg (DURING); arg: a PERIOD
    CONTAINS, // PERIOD(vf, vt) CONTAINS arg (THROUGHOUT); arg: a PERIOD
};

class ValidTimeExtend final : public processor::PhysicalOperator {
public:
    // `arg` reads no column: a constant or a parameter, evaluated when the operator opens.
    ValidTimeExtend(processor::OperatorPtr child, std::string srcColumn, std::vector<processor::AdjacencySpec> specs,
        std::string dstName, std::string relName, ValidTimeCheck check, processor::ExprPtr arg, LogicalType argType,
        std::string label);
    ~ValidTimeExtend() override;

    std::string name() const override { return "ValidTimeExtend"; }
    std::string details() const override;
    bool cloneable() const override { return arg_->stable(); }
    processor::OperatorPtr clonePipeline() const override;
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<processor::SemiMask>& mask) override {
        return child().schema().contains(column) && child().acceptSemiMask(column, mask);
    }

protected:
    void openImpl(processor::ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;
    void closeImpl() override;

private:
    struct State;
    std::unique_ptr<State> state_;
    std::string srcColumn_;
    std::vector<processor::AdjacencySpec> specs_;
    ValidTimeCheck check_;
    processor::ExprPtr arg_;
    LogicalType argType_;
    std::string label_;
};

} // namespace creekdb::temporal
