#pragma once

#include <optional>

#include "processor/graph_reader.h"
#include "processor/physical_expr.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// IX-10..IX-12: lookup in a sorted property index. For every input row, evaluates the values of the first
// index columns (`equal`) and the bounds on the next one, finds the matching rows of each table (one node
// table, or the FROM-TO pairs of one rel table) and appends their INTERNAL_ID: one output row per match.
// Input rows whose values hold a NULL find nothing. The predicates stay above it in the plan: the index only
// narrows the rows they are tested on.
class IndexLookup final : public PhysicalOperator {
public:
    struct Bound {
        ExprPtr value;
        bool inclusive = true;
    };
    IndexLookup(OperatorPtr child, std::vector<table_id_t> tables, std::vector<property_id_t> columns,
        std::vector<ExprPtr> equal, std::optional<Bound> lower, std::optional<Bound> upper, std::string idName,
        std::string label);
    std::string name() const override { return "IndexLookup"; }
    std::string details() const override;
    // OPS-05 / KERN-O4: the key and bound expressions give the same value whenever they run (no RANDOM,
    // NEXTVAL...); parameters are read from the execution. The operator keeps no state between chunks.
    bool expressionsStable() const {
        for (const auto& e : equal_) {
            if (!e->stable()) {
                return false;
            }
        }
        return (!lower_ || lower_->value->stable()) && (!upper_ || upper_->value->stable());
    }

protected:
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    std::vector<table_id_t> tables_;
    std::vector<property_id_t> columns_;
    std::vector<ExprPtr> equal_;
    std::optional<Bound> lower_, upper_;
    std::string label_;
};

} // namespace creekdb::processor
