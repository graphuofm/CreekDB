#pragma once

// FOR SYSTEM TIME FROM a TO b / BETWEEN a AND b (guide/10 TQ-05, TE-02): every version of the rows of
// a table that overlaps a range of transaction time. Versions are rebuilt on the GPU by the storage
// layer (Transaction::versionsBetween: each entity's deltas applied from the nearest anchor).

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "processor/operator/scan.h"
#include "processor/physical_operator.h"

namespace creekdb::temporal {

// Output: idName (INTERNAL_ID of the entity), then the columns. Hidden TX_FROM / TX_TO may be among
// them. Tables without system versioning give their current rows (with NULL TX columns): they keep no
// history.
class SystemVersionScan final : public processor::PhysicalOperator {
public:
    SystemVersionScan(std::vector<catalog::table_id_t> tables, std::string idName, std::vector<processor::ScanColumn> columns,
        int64_t from, std::optional<int64_t> to, std::string label);
    std::string name() const override { return "SystemVersionScan"; }
    std::string details() const override;

protected:
    void openImpl(processor::ExecContext&) override { next_ = 0; }
    std::optional<Chunk> nextImpl(processor::ExecContext& ctx) override;

private:
    std::vector<catalog::table_id_t> tables_;
    std::vector<processor::ScanColumn> columns_;
    int64_t from_;
    std::optional<int64_t> to_;
    std::string label_;
    size_t next_ = 0;
};

} // namespace creekdb::temporal
