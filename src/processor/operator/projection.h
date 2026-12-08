#pragma once

#include "processor/operator/semi_mask.h"
#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// OP-06: one output column per expression. Plain column references move the input column (no
// copy) unless the same column is referenced twice.
class Projection final : public PhysicalOperator {
public:
    // PL-60: every output is an input column or a constant: no kernel runs.
    bool passThrough() const;
    const std::vector<ExprPtr>& expressions() const { return expressions_; }
    Projection(OperatorPtr child, std::vector<ExprPtr> expressions, std::vector<std::string> names);
    std::string name() const override { return "Projection"; }
    void needRows(int64_t rows) override { child().needRows(rows); }
    std::string details() const override;
    bool factorizes() const override { return child().factorizes(); }
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) override;
    bool readsFactorized(size_t) const override { return true; }
    bool cloneable() const override;
    OperatorPtr clonePipeline() const override;

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::vector<ExprPtr> expressions_;
    // Columns computed on an ancestor level, for the pieces that share it: by expression and level.
    // Holds the level: an address alone can come back as another level once the old one is freed.
    struct LiftedColumn {
        FactorLevelPtr level;
        std::shared_ptr<cudf::column> data;
    };
    std::vector<LiftedColumn> lifted_;
};

} // namespace creekdb::processor
