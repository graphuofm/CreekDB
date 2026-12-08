#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_buffer.hpp>

#include "processor/exec_context.h"
#include "processor/transfer.h"
#include "storage/host_accounting.h"

namespace creekdb::processor {

// EE-30: tables moved to host memory when an operator's input exceeds its device-memory budget,
// and back. A table is packed into one contiguous device buffer (cudf::pack), copied to host, and
// restored by copying the bytes back and unpacking.
// EE-05: the bytes go to pinned host memory by an asynchronous copy, so the operator computes on
// while they travel; the device copy is freed when the transfer is done.
class HostTable {
public:
    explicit HostTable(const cudf::table_view& table);
    // Copies back and unpacks; waits for a transfer still under way, in either direction.
    std::unique_ptr<cudf::table> toDevice() const;
    // Starts copying back ahead of toDevice(); false when the device has no room now.
    bool prefetch() const;
    size_t bytes() const { return state_->data.size() + state_->metadata.size(); }
    cudf::size_type numRows() const { return rows_; }
    // Frees the device side of a finished transfer. True when there is none left.
    bool poll() const;
    void finishTransfer() const;

private:
    struct State {
        std::vector<uint8_t> metadata;
        HostBuffer data;
        std::unique_ptr<rmm::device_buffer> packed; // until the copy to host is done
        AsyncCopy toHost;
        std::unique_ptr<rmm::device_buffer> incoming; // prefetched
        AsyncCopy toDevice;
    };
    std::shared_ptr<State> state_;
    cudf::size_type rows_ = 0;
    storage::IntermediateHostBytes accounted_; // storage hook (ST-14): counts in the buffer pool
};

// Rows split into partitions held in host memory: by hash of key columns (equal keys land in the
// same partition) or by ranges of sort keys (partition i holds keys below splitter i).
class SpillPartitions {
public:
    explicit SpillPartitions(int partitions) : parts_(static_cast<size_t>(partitions)) {}
    int size() const { return static_cast<int>(parts_.size()); }
    // Hash partitioning on `keys` (column indices).
    void addHashed(const cudf::table_view& table, const std::vector<cudf::size_type>& keys);
    // Range partitioning: rows go to the partition given by `partitionOf` (INT32, one per row).
    void addRanged(const cudf::table_view& table, const cudf::column_view& partitionOf);
    // The whole table goes to one partition, as one piece.
    void add(int partition, const cudf::table_view& table);
    // All rows of a partition, on the device (an empty table of `like`'s layout if none).
    std::unique_ptr<cudf::table> load(int partition, const cudf::table_view& like) const;
    size_t hostBytes() const { return bytes_; }
    // A partition's pieces, to read one at a time when the whole does not fit.
    const std::vector<HostTable>& pieces(int partition) const { return parts_[static_cast<size_t>(partition)]; }
    size_t partitionBytes(int partition) const;
    // Frees a partition that has been read; its transfers are done first.
    void clear(int partition);

private:
    // Keeps the device memory held by transfers under way bounded.
    void limitInFlight();
    std::vector<std::vector<HostTable>> parts_;
    size_t bytes_ = 0;
    std::vector<std::pair<int, size_t>> inFlight_; // (partition, piece) of transfers under way
    size_t inFlightBytes_ = 0;
};

// Device bytes an operator may hold for one blocking input before spilling (ExecContext's
// memoryBudget, else a quarter of what is neither in use nor cached under the device limit, shared among running queries).
size_t operatorBudget(const ExecContext& ctx);

} // namespace creekdb::processor
