#pragma once

#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// OP-17 UNWIND: one output row per list element; NULL and empty lists give no row.
class Unwind final : public PhysicalOperator {
public:
    Unwind(OperatorPtr child, ExprPtr list, std::string outName);
    std::string name() const override { return "Unwind"; }
    std::string details() const override;
    const ExprPtr& list() const { return list_; }
    // OP-17: segmented expansion: a level with the elements over the input rows. A slice of input
    // rows whose lists do not fit in device memory is halved (EE-30).
    bool factorizes() const override { return true; }
    bool readsFactorized(size_t) const override { return true; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    ExprPtr list_;
    std::optional<FactorizedChunk> input_;
    cudf::size_type position_ = 0;
    cudf::size_type sliceRows_ = 0;
    // (input row, element) of the current slice, emitted in pieces of chunkRows rows.
    std::unique_ptr<cudf::table> exploded_;
    cudf::size_type explodedPosition_ = 0;
};

} // namespace creekdb::processor
