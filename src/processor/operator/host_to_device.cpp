#include "processor/operator/host_to_device.h"

#include "common/gpu.h"
#include "processor/table_function.h"

namespace creekdb::processor {

HostToDevice::HostToDevice(Schema schema, std::shared_ptr<const Rows> rows, std::string label)
    : PhysicalOperator(std::move(schema), {}), rows_(std::move(rows)), label_(std::move(label)) {}

std::string HostToDevice::details() const {
    return label_ + ", " + std::to_string(rows_->size()) + " rows";
}

std::optional<Chunk> HostToDevice::nextImpl(ExecContext&) {
    if (done_) {
        return std::nullopt;
    }
    done_ = true;
    auto chunk = chunkFromRows(schema_, *rows_);
    gpu::transferCounters().toDevice += chunk.table->alloc_size();
    return chunk;
}

} // namespace creekdb::processor
