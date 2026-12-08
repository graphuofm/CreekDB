#pragma once

#include <memory>

#include "processor/physical_operator.h"
#include "processor/spill.h"

namespace creekdb::processor {

// A subplan whose result several operators read (OPTIONAL MATCH and subqueries: the outer rows
// are both the probe side of a join and the input of the correlated pattern; CTEs, RL-03). The first
// reader to open drains the source, once per execution; every reader then streams the materialized
// pieces, and the last one to close frees them. One execution at a time. EE-30: pieces beyond the
// operator's device budget are kept in host memory.
class SharedTable {
public:
    explicit SharedTable(OperatorPtr source) : source_(std::move(source)) {}

    const Schema& schema() const { return source_->schema(); }
    PhysicalOperator& source() const { return *source_; }
    // Drains the source on first use in this execution.
    void materialize(ExecContext& ctx);
    size_t numPieces() const { return pieces_.size(); }
    // Piece i on the device: the shared table, or a copy brought back from host memory.
    std::shared_ptr<const cudf::table> piece(size_t i) const;
    // Forgets the table (end of execution).
    void reset();

private:
    struct Piece {
        std::shared_ptr<const cudf::table> device;
        std::shared_ptr<HostTable> host;
    };
    OperatorPtr source_;
    std::vector<Piece> pieces_;
    bool materialized_ = false;
    std::vector<const class SharedScan*> scans_; // in the plan, the first one prints the source
    size_t closed_ = 0;                          // scans closed in this execution
    friend class SharedScan;
};

// Reads a SharedTable. The first SharedScan of a table prints the source plan in EXPLAIN.
class SharedScan final : public PhysicalOperator {
public:
    explicit SharedScan(std::shared_ptr<SharedTable> table);
    ~SharedScan() override;
    std::string name() const override { return "SharedScan"; }
    std::string details() const override;
    PhysicalOperator* printedSubplan() const override {
        return table_->scans_.front() == this ? &table_->source() : nullptr;
    }
    bool containsWrites() const override { return table_->source().containsWrites(); }

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;
    // A scan left unopened keeps the table from being forgotten at the end of an execution.
    void resetShared() override { table_->reset(); }

private:
    std::shared_ptr<SharedTable> table_;
    size_t nextPiece_ = 0;
    std::shared_ptr<const cudf::table> current_;
    cudf::size_type position_ = 0;
    bool opened_ = false;
};

} // namespace creekdb::processor
