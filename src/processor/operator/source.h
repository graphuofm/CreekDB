#pragma once

#include <memory>

#include "processor/physical_operator.h"

namespace creekdb::processor {

// Emits the rows of an in-memory device table in chunks of ExecContext::chunkRows rows. Used for
// the parameter table of a batched execution, for literal tables and in tests.
class TableSource final : public PhysicalOperator {
public:
    TableSource(std::shared_ptr<const cudf::table> table, Schema schema, std::string label = {});
    static std::unique_ptr<TableSource> fromChunk(Chunk chunk, std::string label = {});
    // KERN-O3: the batch's parameter table: each execution emits ExecContext::parameterTable (the table
    // given here only until the first open), so a cached batched plan reads the batch it runs for.
    static std::unique_ptr<TableSource> parameters(std::shared_ptr<const cudf::table> table, Schema schema);
    bool readsParameterTable() const { return parameters_; }

    std::string name() const override { return "TableSource"; }
    std::string details() const override;

protected:
    void openImpl(ExecContext& ctx) override;
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;
    void closeImpl() override;

private:
    std::shared_ptr<const cudf::table> table_;
    std::string label_;
    bool parameters_ = false;
    cudf::size_type position_ = 0;
};

// One row and one column ("#one", INT8): the input of queries that read no table, e.g.
// UNWIND [1, 2] AS x RETURN x.
class SingleRowSource final : public PhysicalOperator {
public:
    SingleRowSource();
    std::string name() const override { return "SingleRow"; }

protected:
    void openImpl(ExecContext&) override { done_ = false; }
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    bool done_ = false;
};

// No rows (OP-32 EMPTY_RESULT): a plan whose result is known to be empty.
class EmptySource final : public PhysicalOperator {
public:
    explicit EmptySource(Schema schema) : PhysicalOperator(std::move(schema), {}) {}
    std::string name() const override { return "EmptyResult"; }

protected:
    std::optional<Chunk> nextImpl(ExecContext&) override { return std::nullopt; }
};

} // namespace creekdb::processor
