#pragma once

#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// OP-05: keeps the rows where the predicate is TRUE (NULL and FALSE drop the row).
class Filter final : public PhysicalOperator {
public:
    Filter(OperatorPtr child, ExprPtr predicate);
    std::string name() const override { return "Filter"; }
    std::string details() const override {
        return predicate_->toString() + (pushedDown_ ? " (in scan)" : "");
    }
    const ExprPtr& predicate() const { return predicate_; }
    // OP-01: the scan below evaluates the predicate; this operator passes its rows through.
    void markPushedDown() { pushedDown_ = true; }
    bool pushedDown() const { return pushedDown_; }
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) override {
        return child().acceptSemiMask(column, mask);
    }
    // EE-02: the result is a selection over the input (compacted when few rows survive).
    bool factorizes() const override { return true; }
    bool readsFactorized(size_t) const override { return true; }
    bool cloneable() const override { return predicate_->stable(); }
    OperatorPtr clonePipeline() const override;

protected:
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;

private:
    ExprPtr predicate_;
    bool pushedDown_ = false;
};

} // namespace creekdb::processor
