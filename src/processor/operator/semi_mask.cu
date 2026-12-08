#include "processor/operator/semi_mask.h"

#include <cuda/atomic>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "catalog/catalog.h"
#include "processor/graph_reader.h"

namespace creekdb::processor {

namespace {

struct DeviceBitmaps {
    uint16_t tables[SemiMask::MAX_TABLES];
    int64_t bits[SemiMask::MAX_TABLES];
    uint32_t* words[SemiMask::MAX_TABLES];
    int count;
};

constexpr int BLOCK = 256;

__device__ inline uint32_t* findWord(const DeviceBitmaps& b, int64_t id, uint32_t& bit) {
    const auto table = static_cast<uint16_t>(static_cast<uint64_t>(id) >> 48);
    const int64_t offset = id & ((int64_t{1} << 48) - 1);
    for (int t = 0; t < b.count; t++) {
        if (b.tables[t] == table && offset < b.bits[t]) {
            bit = uint32_t{1} << (offset & 31);
            return b.words[t] + (offset >> 5);
        }
    }
    return nullptr;
}

__global__ void addKernel(const int64_t* ids, const cudf::bitmask_type* nulls, int64_t maskOffset, int64_t n,
    DeviceBitmaps bitmaps) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n || (nulls && !cudf::bit_is_set(nulls, static_cast<cudf::size_type>(i + maskOffset)))) {
        return;
    }
    uint32_t bit = 0;
    if (uint32_t* word = findWord(bitmaps, ids[i], bit)) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(*word).fetch_or(bit, cuda::memory_order_relaxed);
    }
}

__global__ void testKernel(const int64_t* ids, const cudf::bitmask_type* nulls, int64_t maskOffset, int64_t n,
    DeviceBitmaps bitmaps, bool* out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (nulls && !cudf::bit_is_set(nulls, static_cast<cudf::size_type>(i + maskOffset))) {
        out[i] = false;
        return;
    }
    uint32_t bit = 0;
    const uint32_t* word = findWord(bitmaps, ids[i], bit);
    out[i] = !word || (*word & bit) != 0;
}

} // namespace

void SemiMask::reset() {
    ready_.store(false, std::memory_order_release);
    bitmaps_.clear();
}

void SemiMask::finish() {
    gpu::stream().sync(); // the add kernels are done before anyone else tests
    ready_.store(true, std::memory_order_release);
}

void SemiMask::allocate(const std::vector<std::pair<uint16_t, int64_t>>& tables) {
    reset();
    if (tables.size() > MAX_TABLES) {
        return; // no mask: readers pass every row
    }
    for (const auto& [table, bits] : tables) {
        Bitmap b{table, bits, std::make_unique<rmm::device_uvector<uint32_t>>(static_cast<size_t>(bits / 32 + 1), gpu::stream())};
        GG_CUDA_CHECK(cudaMemsetAsync(b.words->data(), 0, b.words->size() * sizeof(uint32_t), gpu::stream().get()));
        bitmaps_.push_back(std::move(b));
    }
}

static DeviceBitmaps deviceView(const std::vector<std::pair<uint16_t, std::pair<int64_t, uint32_t*>>>& tables) {
    DeviceBitmaps out{};
    out.count = static_cast<int>(tables.size());
    for (size_t i = 0; i < tables.size(); i++) {
        out.tables[i] = tables[i].first;
        out.bits[i] = tables[i].second.first;
        out.words[i] = tables[i].second.second;
    }
    return out;
}

void SemiMask::add(const cudf::column_view& ids) {
    if (bitmaps_.empty() || ids.size() == 0) {
        return;
    }
    std::vector<std::pair<uint16_t, std::pair<int64_t, uint32_t*>>> tables;
    for (auto& b : bitmaps_) {
        tables.push_back({b.table, {b.bits, b.words->data()}});
    }
    const int64_t n = ids.size();
    addKernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(ids.data<int64_t>(),
        ids.nullable() ? ids.null_mask() : nullptr, ids.offset(), n, deviceView(tables));
    GG_CUDA_CHECK(cudaGetLastError());
}

std::unique_ptr<cudf::column> SemiMask::test(const cudf::column_view& ids) const {
    const int64_t n = ids.size();
    auto out = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8}, ids.size(),
        cudf::mask_state::UNALLOCATED, gpu::stream());
    std::vector<std::pair<uint16_t, std::pair<int64_t, uint32_t*>>> tables;
    for (const auto& b : bitmaps_) {
        tables.push_back({b.table, {b.bits, const_cast<uint32_t*>(b.words->data())}});
    }
    if (n > 0) {
        testKernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(ids.data<int64_t>(),
            ids.nullable() ? ids.null_mask() : nullptr, ids.offset(), n, deviceView(tables),
            out->mutable_view().data<bool>());
        GG_CUDA_CHECK(cudaGetLastError());
    }
    return out;
}

SemiMasker::SemiMasker(OperatorPtr child, std::string column, std::shared_ptr<SemiMask> mask)
    : PhysicalOperator(children(std::move(child))), column_(std::move(column)), mask_(std::move(mask)) {
    schema_ = this->child().schema();
    schema_.require(column_);
}

void SemiMasker::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    mask_->reset();
    active_ = ctx.semiMask && ctx.reader;
    if (active_) {
        // One bitmap per node table; other ids (rel keys, tables added later) pass the test.
        std::vector<std::pair<uint16_t, int64_t>> sized;
        for (const auto* t : ctx.reader->catalog().tables()) {
            if (t->isNode()) {
                sized.emplace_back(static_cast<uint16_t>(t->id), static_cast<int64_t>(ctx.reader->numOffsets(t->id)));
            }
        }
        mask_->allocate(sized);
        active_ = mask_->hasBitmaps();
    }
}

void SemiMasker::closeImpl() {
    if (!keepMask_) {
        mask_->reset();
    }
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> SemiMasker::nextImpl(ExecContext& ctx) {
    auto chunk = child().next(ctx);
    if (!chunk) {
        if (active_) {
            mask_->finish();
        }
        return std::nullopt;
    }
    if (active_) {
        mask_->add(chunk->table->view().column(columnIndex(*chunk, column_)));
    }
    return chunk;
}

} // namespace creekdb::processor
