#pragma once

#include "processor/physical_operator.h"

namespace creekdb::processor {

// RL-01: a VALUE subquery gives at most one row per outer value. The rows of child 0 pass through;
// without counts, more than one row in total is the error (the plan puts a LIMIT 2 below); with
// counts (child 1: one row per key with its number of rows in countColumn, drained in open), a count
// above 1 is.
class SingleRowCheck final : public PhysicalOperator {
public:
    explicit SingleRowCheck(OperatorPtr data);
    SingleRowCheck(OperatorPtr data, OperatorPtr counts, std::string countColumn);
    std::string name() const override { return "SingleRowCheck"; }
    bool drainsChild(size_t i) const override { return i == 1; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    std::string countColumn_;
    int64_t seen_ = 0;
};

// The position of each row within its group, from 1, as a new INT64 column: LIMIT per outer value in a
// correlated subquery. The input comes sorted by the keys, equal keys next to each other across chunks;
// NULLs are equal.
class GroupRank final : public PhysicalOperator {
public:
    GroupRank(OperatorPtr child, std::vector<std::string> keys, std::string output);
    std::string name() const override { return "GroupRank"; }
    std::string details() const override;

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    std::vector<std::string> keys_;
    std::string output_;
    // The keys of the last row so far and its rank.
    std::unique_ptr<cudf::table> lastKeys_;
    int64_t lastRank_ = 0;
};

} // namespace creekdb::processor
