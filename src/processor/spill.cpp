#include "processor/spill.h"

#include <cudf/concatenate.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/hashing.hpp>
#include <cudf/scalar/scalar.hpp>
#include <rmm/device_buffer.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "processor/admission.h"
#include "processor/chunk_util.h"
#include "storage/buffer_manager.h"

namespace creekdb::processor {

HostTable::HostTable(const cudf::table_view& table) : state_(std::make_shared<State>()), rows_(table.num_rows()) {
    auto packed = cudf::pack(table, gpu::stream());
    state_->metadata = *packed.metadata;
    state_->packed = std::move(packed.gpu_data);
    state_->data = HostBuffer(state_->packed->size());
    if (state_->packed->size() > 0) {
        state_->toHost = AsyncCopy(state_->data.data(), state_->packed->data(), state_->packed->size(),
            cudaMemcpyDeviceToHost, state_->data.pinned());
    } else {
        state_->packed.reset();
    }
    accounted_ = storage::IntermediateHostBytes(bytes());
}

bool HostTable::poll() const {
    if (state_->packed && state_->toHost.done()) {
        finishTransfer();
    }
    return !state_->packed;
}

void HostTable::finishTransfer() const {
    state_->toHost.wait();
    state_->packed.reset();
}

bool HostTable::prefetch() const {
    if (state_->incoming || state_->data.size() == 0) {
        return true;
    }
    const auto limit = gpu::memoryLimit();
    if (limit == 0 || gpu::memoryUsed() + state_->data.size() > limit / 2) {
        return false;
    }
    finishTransfer();
    try {
        state_->incoming = std::make_unique<rmm::device_buffer>(state_->data.size(), gpu::stream(), gpu::memoryResource());
    } catch (const std::bad_alloc&) {
        return false;
    }
    state_->toDevice = AsyncCopy(state_->incoming->data(), state_->data.data(), state_->data.size(),
        cudaMemcpyHostToDevice, state_->data.pinned());
    return true;
}

std::unique_ptr<cudf::table> HostTable::toDevice() const {
    finishTransfer();
    if (state_->data.size() > 0 && !state_->incoming) {
        state_->incoming = std::make_unique<rmm::device_buffer>(state_->data.size(), gpu::stream(), gpu::memoryResource());
        state_->toDevice = AsyncCopy(state_->incoming->data(), state_->data.data(), state_->data.size(),
            cudaMemcpyHostToDevice, state_->data.pinned());
    }
    state_->toDevice.wait();
    static const uint8_t none = 0;
    auto view = cudf::unpack(state_->metadata.data(),
        state_->incoming ? static_cast<const uint8_t*>(state_->incoming->data()) : &none);
    auto table = std::make_unique<cudf::table>(view, gpu::stream());
    gpu::stream().sync(); // the copy is done before the buffer goes away
    state_->incoming.reset();
    return table;
}

void SpillPartitions::limitInFlight() {
    // Finished transfers free their device memory; past a share of the device, wait for the oldest.
    std::vector<std::pair<int, size_t>> still;
    for (const auto& [p, i] : inFlight_) {
        const auto& piece = parts_[static_cast<size_t>(p)][i];
        if (piece.poll()) {
            inFlightBytes_ -= piece.bytes();
        } else {
            still.emplace_back(p, i);
        }
    }
    inFlight_ = std::move(still);
    // A small device can't lend 64 MiB to one operator's copies.
    const size_t allowed = std::max<size_t>(gpu::memoryLimit() / 16, std::min<size_t>(gpu::memoryLimit() / 8, size_t{1} << 26));
    size_t next = 0;
    while (inFlightBytes_ > allowed && next < inFlight_.size()) {
        const auto& piece = parts_[static_cast<size_t>(inFlight_[next].first)][inFlight_[next].second];
        piece.finishTransfer();
        inFlightBytes_ -= piece.bytes();
        next++;
    }
    inFlight_.erase(inFlight_.begin(), inFlight_.begin() + static_cast<long>(next));
}

void SpillPartitions::addHashed(const cudf::table_view& table, const std::vector<cudf::size_type>& keys) {
    if (table.num_rows() == 0) {
        return;
    }
    // Partition = murmur3(keys) mod n: equal keys (also NULLs) meet in one partition.
    auto keyColumns = table.select(keys);
    std::unique_ptr<cudf::column> hash;
    if (cudf::has_nested_columns(keyColumns)) {
        // cuDF mixes validity bits into the hash of a nested value only when the table has a NULL
        // somewhere, so the same list hashes differently in a chunk with NULLs and in one without. With
        // a NULL row behind them all chunks hash alike.
        auto map = gpu::int64Sequence(-1, 1);
        auto nullRow = gatherTable(keyColumns, map->view(), true);
        auto extended = cudf::concatenate(std::vector<cudf::table_view>{keyColumns, nullRow->view()}, gpu::stream());
        auto all = cudf::hashing::murmurhash3_x86_32(extended->view(), cudf::DEFAULT_HASH_SEED, gpu::stream());
        hash = std::make_unique<cudf::column>(cudf::slice(all->view(), {0, table.num_rows()})[0], gpu::stream());
    } else {
        hash = cudf::hashing::murmurhash3_x86_32(keyColumns, cudf::DEFAULT_HASH_SEED, gpu::stream());
    }
    cudf::numeric_scalar<uint32_t> n(static_cast<uint32_t>(size()), true, gpu::stream());
    auto partitionOf = cudf::binary_operation(hash->view(), n, cudf::binary_operator::MOD,
        cudf::data_type{cudf::type_id::INT32}, gpu::stream());
    addRanged(table, partitionOf->view());
}

void SpillPartitions::addRanged(const cudf::table_view& table, const cudf::column_view& partitionOf) {
    if (table.num_rows() == 0) {
        return;
    }
    // Stable: rows keep their input order within a partition (cudf::partition does not promise it),
    // so a range-partitioned stable sort stays stable and spilled results are deterministic. GPU-B5: a
    // radix pass over the partition number, not a sort of the rows.
    std::vector<int32_t> offsets;
    auto order = gpu::stablePartitionOrder(partitionOf, size(), offsets);
    auto partitioned = gatherTable(table, order->view());
    for (int p = 0; p < size(); p++) {
        if (offsets[p] == offsets[p + 1]) {
            continue;
        }
        auto slice = cudf::slice(partitioned->view(), {offsets[p], offsets[p + 1]})[0];
        parts_[p].emplace_back(slice);
        bytes_ += parts_[p].back().bytes();
        inFlight_.emplace_back(p, parts_[p].size() - 1);
        inFlightBytes_ += parts_[p].back().bytes();
        limitInFlight();
    }
}

void SpillPartitions::add(int partition, const cudf::table_view& table) {
    if (table.num_rows() == 0) {
        return;
    }
    parts_[static_cast<size_t>(partition)].emplace_back(table);
    const auto& piece = parts_[static_cast<size_t>(partition)].back();
    bytes_ += piece.bytes();
    inFlight_.emplace_back(partition, parts_[static_cast<size_t>(partition)].size() - 1);
    inFlightBytes_ += piece.bytes();
    limitInFlight();
}

size_t SpillPartitions::partitionBytes(int partition) const {
    size_t total = 0;
    for (const auto& piece : parts_[static_cast<size_t>(partition)]) {
        total += piece.bytes();
    }
    return total;
}

void SpillPartitions::clear(int partition) {
    std::vector<std::pair<int, size_t>> still;
    for (const auto& [p, i] : inFlight_) {
        if (p == partition) {
            const auto& piece = parts_[static_cast<size_t>(p)][i];
            piece.finishTransfer();
            inFlightBytes_ -= piece.bytes();
        } else {
            still.emplace_back(p, i);
        }
    }
    inFlight_ = std::move(still);
    auto& pieces = parts_[static_cast<size_t>(partition)];
    bytes_ -= partitionBytes(partition);
    pieces.clear();
}

std::unique_ptr<cudf::table> SpillPartitions::load(int partition, const cudf::table_view& like) const {
    const auto& pieces = parts_[static_cast<size_t>(partition)];
    if (pieces.empty()) {
        return cudf::empty_like(like);
    }
    std::vector<std::unique_ptr<cudf::table>> tables;
    std::vector<cudf::table_view> views;
    for (const auto& h : pieces) {
        tables.push_back(h.toDevice());
        views.push_back(tables.back()->view());
    }
    // The next partition starts coming back while this one is processed (EE-05).
    if (partition + 1 < size()) {
        for (const auto& h : parts_[static_cast<size_t>(partition) + 1]) {
            if (!h.prefetch()) {
                break;
            }
        }
    }
    if (tables.size() == 1) {
        return std::move(tables[0]);
    }
    return cudf::concatenate(views, gpu::stream());
}

size_t operatorBudget(const ExecContext& ctx) {
    if (ctx.memoryBudget > 0) {
        return static_cast<size_t>(ctx.memoryBudget);
    }
    auto limit = gpu::memoryLimit();
    if (limit == 0) {
        return SIZE_MAX;
    }
    // KERN-E2: cached column chunks do not count as used. They are evicted when an allocation finds no room (the
    // memory governor's failure handler), so a warm database must not make operators spill: the budget is a share
    // of what is neither allocated nor cache, as the governor's admission counts it. Chunks pinned by running scans
    // (this query's input among them) cannot be evicted but count as cache here: the buffer manager does not count
    // pinned bytes (a pin is a shared_ptr reference), so the budget can be that much too high and the operator then
    // overflows to host memory instead of spilling.
    const auto used = gpu::memoryUsed();
    const auto cache = storage::totalCacheBytes();
    const auto held = used > cache ? used - cache : 0;
    // EE-22: a share of that among the queries running.
    const auto sharing = static_cast<size_t>(std::max(1, QueryAdmission::instance().activeQueries()));
    return held >= limit ? 0 : static_cast<size_t>((limit - held) / 4 / sharing);
}

} // namespace creekdb::processor
