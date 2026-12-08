#pragma once

#include <atomic>
#include <memory>
#include <vector>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <rmm/device_uvector.hpp>

#include "processor/physical_operator.h"

namespace creekdb::processor {

// OP-10: the set of INTERNAL_IDs seen on one side of a join, one device bitmap per node table. The
// other side's scan or extend tests its rows against it (sideways information passing). The mask
// is ready when the build side has been drained; until then, and when masks are disabled, readers
// pass every row.
class SemiMask {
public:
    static constexpr size_t MAX_TABLES = 16;

    // Sizes the bitmaps for the tables ids can belong to: (table id, offsets in that table).
    void allocate(const std::vector<std::pair<uint16_t, int64_t>>& tables);
    void add(const cudf::column_view& ids);
    // Readers on other streams (morsel workers) see every id added once this returned.
    void finish();
    bool ready() const { return ready_.load(std::memory_order_acquire); }
    void reset();
    // BOOL8: the id may be in the set: it is, or it belongs to a table without a bitmap (nothing
    // is known about those); NULL is not. Requires ready().
    std::unique_ptr<cudf::column> test(const cudf::column_view& ids) const;
    bool hasBitmaps() const { return !bitmaps_.empty(); }

private:
    struct Bitmap {
        uint16_t table;
        int64_t bits;
        std::unique_ptr<rmm::device_uvector<uint32_t>> words;
    };
    std::vector<Bitmap> bitmaps_;
    std::atomic<bool> ready_{false};
};

// OP-10 SEMI_MASKER: passes the build side of a join through and fills the mask from its key column.
class SemiMasker final : public PhysicalOperator {
public:
    SemiMasker(OperatorPtr child, std::string column, std::shared_ptr<SemiMask> mask);
    std::string name() const override { return "SemiMasker"; }
    std::string details() const override { return column_; }
    const std::shared_ptr<SemiMask>& mask() const { return mask_; }
    // PL-25: under a materialized table: the mask outlives this operator's close.
    void keepMaskAfterClose() { keepMask_ = true; }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::string column_;
    std::shared_ptr<SemiMask> mask_;
    bool active_ = false;
    bool keepMask_ = false;
};

} // namespace creekdb::processor
