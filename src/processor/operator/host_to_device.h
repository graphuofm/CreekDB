#pragma once

#include <memory>
#include <vector>

#include "creekdb/value.h"
#include "processor/physical_operator.h"

namespace creekdb::processor {

// PL-64: the boundary between the control plane and the GPU pipeline. Rows computed on the host
// (catalog table functions, answers from statistics) become device columns here, and only here;
// the planner puts one wherever a host-side result feeds the plan.
class HostToDevice final : public PhysicalOperator {
public:
    using Rows = std::vector<std::vector<Value>>;
    HostToDevice(Schema schema, std::shared_ptr<const Rows> rows, std::string label);

    std::string name() const override { return "HostToDevice"; }
    std::string details() const override;
    const char* device() const override { return "HOST"; }

protected:
    void openImpl(ExecContext&) override { done_ = false; }
    std::optional<Chunk> nextImpl(ExecContext& ctx) override;

private:
    std::shared_ptr<const Rows> rows_;
    std::string label_;
    bool done_ = false;
};

} // namespace creekdb::processor
