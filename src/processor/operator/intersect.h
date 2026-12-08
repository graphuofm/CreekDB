#pragma once

#include <string>
#include <vector>

#include "processor/operator/extend.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// OP-09: worst-case optimal extension for cyclic patterns. For every input row the new node must be
// adjacent to the node of each arm: the arms' sorted adjacency lists are intersected. Only the
// shortest list of a row is walked and each of its elements is looked up by binary search in the
// others, so work is bounded by the smallest list instead of by the intermediate result a chain of
// extends would produce. Parallel edges give one output row per combination of edges.
// Output: the input columns, the new node's INTERNAL_ID, one rel INTERNAL_ID per arm.
struct IntersectArm {
    std::string source;     // input column: the arm's node
    AdjacencySpec adjacency; // its edges to the new node
    std::string relName;
};

class Intersect final : public PhysicalOperator {
public:
    static constexpr size_t MAX_ARMS = 8;

    Intersect(OperatorPtr child, std::vector<IntersectArm> arms, std::string dstName);
    ~Intersect() override;

    std::string name() const override { return "Intersect"; }
    std::string details() const override;
    bool factorizes() const override { return true; }
    bool readsFactorized(size_t) const override { return true; }

    // Plan rewrites: one more arm, for a pattern closing on a further node.
    void addArm(IntersectArm arm);
    size_t numArms() const { return arms_.size(); }
    const std::string& dstName() const { return dstName_; }
    uint16_t armDstTable() const { return arms_[0].adjacency.dstTable; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    struct State;
    std::unique_ptr<State> state_;
    std::vector<IntersectArm> arms_;
    std::string dstName_;
};

} // namespace creekdb::processor
