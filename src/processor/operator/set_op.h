#pragma once

#include "processor/physical_operator.h"
#include "processor/spill.h"

namespace creekdb::processor {

// CY-96: INTERSECT, EXCEPT and their ALL forms over whole rows, by position, with SQL's rules: NULLs
// are equal, NaNs are equal. A row that appears m times on the left and n times on the right appears
//   INTERSECT 1 time if m, n > 0;  INTERSECT ALL min(m, n) times;
//   EXCEPT 1 time if m > 0 and n = 0;  EXCEPT ALL max(m - n, 0) times.
// Both sides are collected and sorted together; the rows of each group of equal rows then say what
// stays. Past the memory budget both sides are hash-partitioned to host memory on all columns (equal
// rows meet in one partition) and each partition is computed on its own. The output is sorted within
// a partition, which promises nothing about the whole.
class SetOperation final : public PhysicalOperator {
public:
    enum class Kind : uint8_t { INTERSECT, EXCEPT };

    SetOperation(Kind kind, bool all, OperatorPtr left, OperatorPtr right);

    std::string name() const override { return "SetOperation"; }
    std::string details() const override;
    bool drainsChild(size_t) const override { return true; }
    int spilledPartitions() const { return spilledCount_; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::unique_ptr<cudf::table> compute(const cudf::table_view& left, const cudf::table_view& right) const;

    Kind kind_;
    bool all_;
    bool done_ = false;
    std::unique_ptr<SpillPartitions> spilledLeft_, spilledRight_;
    int partition_ = -1;
    int spilledCount_ = 0;
};

} // namespace creekdb::processor
