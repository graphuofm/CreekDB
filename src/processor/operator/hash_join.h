#pragma once

#include <memory>

#include "processor/spill.h"

#include "processor/operator/semi_mask.h"
#include "processor/physical_operator.h"

namespace cudf {
class hash_join;
class filtered_join;
} // namespace cudf

namespace creekdb::processor {

enum class JoinType : uint8_t {
    INNER,
    LEFT, // OPTIONAL MATCH: probe rows without a match get NULL build columns
    SEMI, // probe rows with at least one match
    ANTI, // probe rows without a match
    MARK, // every probe row plus a BOOL column: has a match (EXISTS)
};

const char* joinTypeName(JoinType type);

// OP-08: hash join. Child 0 is the probe side (streamed), child 1 the build side (drained in
// open()). Keys are compared with equality; NULL keys never match. Output: the probe columns,
// then (INNER, LEFT) the build columns listed in buildOutput, or (MARK) the mark column.
class HashJoin final : public PhysicalOperator {
public:
    HashJoin(JoinType type, OperatorPtr probe, OperatorPtr build, std::vector<std::string> probeKeys,
        std::vector<std::string> buildKeys, std::vector<std::string> buildOutput,
        std::string markName = {});
    ~HashJoin() override;

    std::string name() const override { return "HashJoin"; }
    std::string details() const override;
    JoinType joinType() const { return type_; }
    // The build rows were computed from the probe rows' own key values (OPTIONAL MATCH, EXISTS, COUNT):
    // a row finds them by those values, so a NULL key matches the NULL it came from.
    void setNullKeysMatch() { nullKeysMatch_ = true; }
    // PL-65: the planner expects the build side not to fit: partition from the start, into this many.
    void planSpill(int partitions) { plannedPartitions_ = partitions; }
    const std::vector<std::string>& probeKeys() const { return probeKeys_; }
    const std::vector<std::string>& buildKeys() const { return buildKeys_; }
    bool drainsChild(size_t i) const override { return i == 1; }
    // Rows of an inner or semi join come from probe rows that match: a mask on a probe column
    // applies below.
    bool acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) override;

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    JoinType type_;
    std::vector<std::string> probeKeys_, buildKeys_, buildOutput_;
    std::vector<int> probeKeyIdx_, buildKeyIdx_, buildOutputIdx_;
    Chunk build_;
    bool nullKeysMatch_ = false;
    std::vector<std::unique_ptr<cudf::column>> buildKeyColumns_; // what the hash table's keys point to
    std::unique_ptr<cudf::hash_join> hashJoin_;
    std::unique_ptr<cudf::filtered_join> filteredJoin_;

    // EE-30 Grace hash join: when the build side exceeds the memory budget, both sides are
    // hash-partitioned by their keys into host memory and joined partition by partition.
    void buildHashTable();
    // Joins one probe chunk: joinChunk all at once (the output can't outgrow the probe side, or the
    // build side is empty), joinPiece a slice per call (see the cpp).
    std::optional<Chunk> joinProbe(Chunk probe, ExecContext& ctx);
    std::optional<Chunk> joinChunk(Chunk probe);
    std::optional<Chunk> joinPiece(ExecContext& ctx);
    std::optional<Chunk> current_; // the probe chunk joinPiece is going through
    cudf::size_type currentPos_ = 0;
    cudf::size_type pieceRows_ = 0; // probe rows to try for the next piece
    std::unique_ptr<class SpillPartitions> spilledBuild_, spilledProbe_;
    int partition_ = -1;
    bool probeSpilled_ = false;
    bool deterministic_ = false; // CFG-35: output rows ordered by (probe row, build row)
    int spilledCount_ = 0; // partitions of the last open (kept after close, for tests/PROFILE)
    int plannedPartitions_ = 0;
public:
    // Partitions used when the build side spilled (0: it fit in memory). For tests and PROFILE.
    int spilledPartitions() const;
};

// OP-11: cartesian product. Child 0 streamed, child 1 drained in open(). Output: left columns,
// then right columns. Large products are emitted in pieces of about ExecContext::chunkRows rows.
// With outer set, an empty right side gives every left row once with NULL right columns
// (OPTIONAL MATCH of a pattern unrelated to the rows so far).
class CrossProduct final : public PhysicalOperator {
public:
    CrossProduct(OperatorPtr left, OperatorPtr right, bool outer = false);
    std::string name() const override { return "CrossProduct"; }
    // Factorized output: a level whose rows follow by index arithmetic, gathered when needed (a
    // COUNT never gathers). The right side is held once and never copied per left row.
    bool factorizes() const override { return true; }
    bool readsFactorized(size_t i) const override { return i == 0; }
    bool drainsChild(size_t i) const override { return i == 1; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    std::optional<FactorizedChunk> nextFactorizedImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::shared_ptr<const Chunk> right_;
    std::optional<FactorizedChunk> factorizedLeft_;
    bool outer_;
    std::optional<Chunk> left_;
    cudf::size_type leftPos_ = 0;
};

} // namespace creekdb::processor
