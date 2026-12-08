#pragma once

#include <vector>

#include <functional>

#include "graph/csr.h"
#include "processor/graph_reader.h"
#include "processor/operator/semi_mask.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// One direction of a relationship table's adjacency (graph::CsrView, owned by storage / the graph
// module) with the tables it connects: the node at offset o of srcTable has neighbors
// csr.indices[csr.offsets[o] .. csr.offsets[o + 1]) (offsets within dstTable) through the
// relationships csr.edgeIds[...] (offsets within relTable; position when edgeIds is null).
struct AdjacencyView {
    graph::CsrView csr;
    uint16_t srcTable = 0;
    uint16_t dstTable = 0;
    uint16_t relTable = 0;
};

// Which adjacency to fetch when a plan runs: one direction of a rel FROM-TO pair.
struct AdjacencySpec {
    uint16_t connection = 0;
    uint16_t srcTable = 0;
    uint16_t dstTable = 0;
    bool backward = false;
    // tstorage hook (TK-07): AT VALID TIME <constant> on this rel: its snapshot CSR when there is one.
    std::optional<Value> snapshot = std::nullopt;
};
// The topology a spec reads, and its direction.
std::shared_ptr<const graph::Topology> resolveTopology(const GraphReader& reader, const AdjacencySpec& spec);

inline constexpr int64_t INTERNAL_ID_OFFSET_MASK = (int64_t{1} << 48) - 1;
inline int64_t internalID(uint16_t table, int64_t offset) {
    return (static_cast<int64_t>(table) << 48) | offset;
}

// OP-04 single-hop extend: for every input row and every adjacency list it has in any of the given
// CSR views (one per relationship table and direction; a row uses the views whose srcTable
// matches its node's table), one output row: the input row, the neighbor's internal ID and the
// relationship's internal ID. Rows with a NULL source give nothing. Output is produced in pieces
// of at most ExecContext::chunkRows rows (load-balanced: one thread per output row).
class Extend final : public PhysicalOperator {
public:
    Extend(OperatorPtr child, std::string srcColumn, std::vector<AdjacencyView> views,
        std::string dstName, std::string relName, std::string label = {});
    ~Extend() override;

    // Fetches the adjacency views when the operator opens (after its input has run, so writes
    // below it in the plan are visible). Replaces the views given to the constructor.
    using Resolver = std::function<std::vector<AdjacencyView>(const GraphReader&,
        std::vector<std::shared_ptr<const void>>& owners)>;
    void setResolver(Resolver resolver) { resolver_ = std::move(resolver); }
    // The usual resolver: these adjacencies through GraphReader::topology.
    void setAdjacency(std::vector<AdjacencySpec> specs);
    const std::vector<AdjacencySpec>& adjacency() const { return specs_; }
    const std::string& sourceColumn() const { return srcColumn_; }
    const std::string& dstName() const { return schema_.names[child().schema().size()]; }
    const std::string& relName() const { return schema_.names.back(); }
    bool hasRel() const { return schema_.size() == child().schema().size() + 2; }

    std::string name() const override { return "Extend"; }
    const std::shared_ptr<SemiMask>& neighborMask() const { return neighborMask_; }
    // PL-27: rows of the neighbor's tables, for what a mask on them keeps.
    void setNeighborRows(double rows) { neighborRows_ = rows; }
    double neighborRows() const { return neighborRows_; }
    // Keeps the owner of the adjacency arrays alive while the plan exists.
    void keepAlive(std::shared_ptr<const void> owner) { owners_.push_back(std::move(owner)); }
    std::string details() const override;
    // EE-03: output stays unexpanded: a level per piece of at most chunkRows rows over the input.
    bool factorizes() const override { return true; }
    bool readsFactorized(size_t) const override { return true; }
    bool cloneable() const override { return !specs_.empty() || !resolver_; }
    OperatorPtr clonePipeline() const override;
    // OP-10: a mask on the neighbor is applied to the expansion; one on an input column goes below.
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) override;

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    struct State;
    struct FactorizedState;
    std::unique_ptr<FactorizedState> factorized_;
    std::string srcColumn_;
    std::vector<AdjacencyView> views_;
    std::shared_ptr<void> deviceViews_; // views_ as the device array the kernels read
    std::string label_;
    std::unique_ptr<State> state_;
    std::vector<std::shared_ptr<const void>> owners_;
    Resolver resolver_;
    std::shared_ptr<SemiMask> neighborMask_;
    double neighborRows_ = 0;
    std::vector<AdjacencySpec> specs_;
};

} // namespace creekdb::processor
