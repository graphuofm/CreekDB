#include "processor/operator/extend.h"

#include <algorithm>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/binary_search.h>
#include <thrust/scan.h>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "processor/physical_expr.h"

namespace creekdb::processor {

namespace {

// The adjacency views as a device array: a pattern over many tables has hundreds, more than fit in
// kernel arguments.
struct ViewSet {
    const AdjacencyView* views;
    int count;
};

// Uploaded once per open: `holder` is reset when the views change.
ViewSet uploadViews(const std::vector<AdjacencyView>& views, std::shared_ptr<void>& holder) {
    if (!holder) {
        auto buffer = std::make_shared<rmm::device_buffer>(views.size() * sizeof(AdjacencyView), gpu::stream(),
            gpu::memoryResource());
        if (!views.empty()) {
            GG_CUDA_CHECK(cudaMemcpyAsync(buffer->data(), views.data(), buffer->size(), cudaMemcpyHostToDevice,
                gpu::stream().get()));
            gpu::stream().sync();
        }
        holder = std::move(buffer);
    }
    return ViewSet{static_cast<const AdjacencyView*>(static_cast<rmm::device_buffer*>(holder.get())->data()),
        static_cast<int>(views.size())};
}

constexpr int BLOCK = 256;

__device__ inline int64_t viewDegree(const AdjacencyView& v, int64_t id) {
    if (static_cast<uint16_t>(static_cast<uint64_t>(id) >> 48) != v.srcTable) {
        return 0;
    }
    const int64_t o = id & INTERNAL_ID_OFFSET_MASK;
    if (o < 0 || o >= v.csr.numSources) {
        return 0;
    }
    return v.csr.offsets[o + 1] - v.csr.offsets[o];
}

__global__ void degreeKernel(const int64_t* src, const cudf::bitmask_type* mask, int64_t maskOffset,
    int64_t n, ViewSet set, int64_t* degree) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if (mask && !cudf::bit_is_set(mask, static_cast<cudf::size_type>(i + maskOffset))) {
        degree[i] = 0;
        return;
    }
    int64_t d = 0;
    for (int v = 0; v < set.count; v++) {
        d += viewDegree(set.views[v], src[i]);
    }
    degree[i] = d;
}

// One thread per output row j in [begin, end): finds its input row by binary search over the
// inclusive scan of degrees, then its neighbor.
__global__ void expandKernel(const int64_t* src, const int64_t* scan, const int64_t* degree,
    int64_t n, int64_t begin, int64_t end, ViewSet set, int32_t* parent, int64_t* dst,
    int64_t* rel) {
    const int64_t j = begin + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= end) {
        return;
    }
    // First row whose inclusive scan exceeds j.
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (scan[mid] > j) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    const int64_t i = lo;
    int64_t k = j - (scan[i] - degree[i]);
    const int64_t id = src[i];
    const int64_t o = id & INTERNAL_ID_OFFSET_MASK;
    for (int v = 0; v < set.count; v++) {
        const AdjacencyView& view = set.views[v];
        const int64_t d = viewDegree(view, id);
        if (k < d) {
            const int64_t pos = view.csr.offsets[o] + k;
            parent[j - begin] = static_cast<int32_t>(i);
            dst[j - begin] = (static_cast<int64_t>(view.dstTable) << 48) | view.csr.indices[pos];
            if (rel) {
                rel[j - begin] = (static_cast<int64_t>(view.relTable) << 48) |
                                 (view.csr.edgeIds ? view.csr.edgeIds[pos] : pos);
            }
            return;
        }
        k -= d;
    }
}

// Rows of the input with output positions in [begin, end) are [first, last); counts[r] = how many
// of their output rows fall in the range.
__global__ void pieceCountsKernel(const int64_t* scan, const int64_t* degree, int64_t first, int64_t n,
    int64_t begin, int64_t end, int64_t* counts) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t r = first + i;
    const int64_t high = scan[r] < end ? scan[r] : end;
    const int64_t rowBegin = scan[r] - degree[r];
    const int64_t low = rowBegin > begin ? rowBegin : begin;
    counts[i] = high > low ? high - low : 0;
}

cuda::stream_ref streamView() {
    return gpu::stream();
}

// What a level of one input chunk's expansion needs: shared by the chunk's pieces.
struct Expansion {
    std::shared_ptr<cudf::column> sources;
    rmm::device_uvector<int64_t> degree;
    rmm::device_uvector<int64_t> scan;
    ViewSet set;
    int64_t total = 0;
    Expansion() : degree(0, streamView()), scan(0, streamView()) {}
};

enum LazySlots { DST_SLOT = 0, REL_SLOT = 1 };

class ExtendLevel final : public LazyLevel {
public:
    ExtendLevel(std::shared_ptr<const Expansion> e, int64_t begin, int64_t end)
        : e_(std::move(e)), begin_(begin), end_(end) {}

    void fill(FactorLevel& level) const override {
        const int64_t m = end_ - begin_;
        bool withDst = false, withRel = false;
        for (const auto& c : level.columns) {
            withDst |= c.lazySlot == DST_SLOT;
            withRel |= c.lazySlot == REL_SLOT;
        }
        rmm::device_uvector<int32_t> parent(m, streamView());
        rmm::device_uvector<int64_t> dst(m, streamView());
        rmm::device_uvector<int64_t> rel(withRel ? m : 0, streamView());
        auto src = e_->sources->view();
        expandKernel<<<(m + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(src.data<int64_t>(),
            e_->scan.data(), e_->degree.data(), src.size(), begin_, end_, e_->set, parent.data(), dst.data(),
            withRel ? rel.data() : nullptr);
        GG_CUDA_CHECK(cudaGetLastError());
        level.parent = std::make_shared<cudf::column>(std::move(parent), rmm::device_buffer{}, 0);
        std::shared_ptr<cudf::column> dstColumn, relColumn;
        if (withDst) {
            dstColumn = std::make_shared<cudf::column>(std::move(dst), rmm::device_buffer{}, 0);
        }
        if (withRel) {
            relColumn = std::make_shared<cudf::column>(std::move(rel), rmm::device_buffer{}, 0);
        }
        for (auto& c : level.columns) {
            if (c.lazySlot == DST_SLOT) {
                c.data = dstColumn;
            } else if (c.lazySlot == REL_SLOT) {
                c.data = relColumn;
            }
            c.lazySlot = -1;
        }
    }

    LevelSegments segments() const override {
        const auto* scan = e_->scan.data();
        const auto n = static_cast<int64_t>(e_->scan.size());
        // First row whose scan exceeds begin / reaches end. For the whole expansion all rows will
        // do, rows without edges have a count of 0, and looking takes two waits for the GPU.
        int64_t first = 0, last = n;
        if (begin_ != 0 || end_ != e_->total) {
            auto policy = rmm::exec_policy(streamView(), gpu::memoryResource());
            first = thrust::upper_bound(policy, scan, scan + n, begin_) - scan;
            last = std::min<int64_t>(n, (thrust::lower_bound(policy, scan, scan + n, end_) - scan) + 1);
        }
        LevelSegments out;
        out.begin = static_cast<cudf::size_type>(first);
        out.end = static_cast<cudf::size_type>(last);
        const int64_t rows = last - first;
        auto counts = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
            static_cast<cudf::size_type>(rows), cudf::mask_state::UNALLOCATED, gpu::stream());
        pieceCountsKernel<<<(rows + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(scan,
            e_->degree.data(), first, rows, begin_, end_, counts->mutable_view().data<int64_t>());
        GG_CUDA_CHECK(cudaGetLastError());
        out.counts = std::move(counts);
        return out;
    }

private:
    std::shared_ptr<const Expansion> e_;
    int64_t begin_, end_;
};

Schema extendSchema(const Schema& in, const std::string& src, const std::string& dstName,
    const std::string& relName) {
    if (in.types[in.require(src)].id() != TypeID::INTERNAL_ID) {
        throw InternalException("extend from a column of type " + in.types[in.require(src)].toString());
    }
    Schema s = in;
    s.add(dstName, TypeID::INTERNAL_ID);
    if (!relName.empty()) {
        s.add(relName, TypeID::INTERNAL_ID);
    }
    return s;
}

} // namespace

struct Extend::FactorizedState {
    std::optional<FactorizedChunk> input;
    std::shared_ptr<Expansion> expansion;
    int64_t position = 0;
};

struct Extend::State {
    std::optional<Chunk> input;
    rmm::device_uvector<int64_t> degree{0, streamView()};
    rmm::device_uvector<int64_t> scan{0, streamView()};
    int64_t total = 0;
    int64_t position = 0;
};

Extend::Extend(OperatorPtr child, std::string srcColumn, std::vector<AdjacencyView> views,
    std::string dstName, std::string relName, std::string label)
    : PhysicalOperator(children(std::move(child))), srcColumn_(std::move(srcColumn)),
      views_(std::move(views)), label_(std::move(label)) {
    schema_ = extendSchema(this->child().schema(), srcColumn_, dstName, relName);
}

Extend::~Extend() = default;

std::string Extend::details() const {
    std::string s = srcColumn_ + " -> " + schema_.names[child().schema().size()];
    if (!label_.empty()) {
        s += " via " + label_;
    }
    return s;
}

bool Extend::acceptSemiMask(const std::string& column, const std::shared_ptr<SemiMask>& mask) {
    if (column == schema_.names[child().schema().size()]) {
        neighborMask_ = mask;
        return true;
    }
    return child().schema().contains(column) && child().acceptSemiMask(column, mask);
}

std::shared_ptr<const graph::Topology> resolveTopology(const GraphReader& reader, const AdjacencySpec& spec) {
    std::shared_ptr<const graph::Topology> topology;
    if (spec.snapshot) {
        topology = reader.snapshotTopology(spec.connection, *spec.snapshot);
    }
    return topology ? topology : reader.topology(spec.connection);
}

OperatorPtr Extend::clonePipeline() const {
    const auto first = child().schema().size();
    auto copy = std::make_unique<Extend>(child().clonePipeline(), srcColumn_, views_, schema_.names[first],
        hasRel() ? schema_.names[first + 1] : std::string(), label_);
    copy->owners_ = owners_;
    copy->neighborMask_ = neighborMask_;
    if (!specs_.empty()) {
        copy->setAdjacency(specs_);
    }
    return copy;
}

void Extend::setAdjacency(std::vector<AdjacencySpec> specs) {
    specs_ = specs;
    setResolver([specs = std::move(specs)](const GraphReader& r, std::vector<std::shared_ptr<const void>>& owners) {
        std::vector<AdjacencyView> views;
        for (const auto& s : specs) {
            auto topology = resolveTopology(r, s);
            views.push_back({s.backward ? topology->backward.view() : topology->forward.view(), s.srcTable, s.dstTable,
                s.connection});
            owners.push_back(std::move(topology));
        }
        return views;
    });
}

void Extend::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    state_ = std::make_unique<State>();
    factorized_ = std::make_unique<FactorizedState>();
    if (resolver_) {
        owners_.clear();
        views_ = resolver_(*ctx.reader, owners_);
        deviceViews_.reset();
    }
}

void Extend::closeImpl() {
    state_.reset();
    factorized_.reset();
    if (resolver_) {
        // Resolved at open, for this execution: a plan kept for later (OPS-05) must not pin the topologies.
        views_.clear();
        owners_.clear();
        deviceViews_.reset();
    }
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> Extend::nextImpl(ExecContext& ctx) {
    auto& st = *state_;
    ViewSet set = uploadViews(views_, deviceViews_);
    while (!st.input || st.position >= st.total) {
        st.input = child().next(ctx);
        if (!st.input) {
            return std::nullopt;
        }
        const int64_t n = st.input->numRows();
        auto srcCol = st.input->table->view().column(columnIndex(*st.input, srcColumn_));
        st.degree.resize(n, streamView());
        st.scan.resize(n, streamView());
        if (set.count > 0 && n > 0) {
            degreeKernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(
                srcCol.data<int64_t>(), srcCol.nullable() ? srcCol.null_mask() : nullptr,
                srcCol.offset(), n, set, st.degree.data());
            GG_CUDA_CHECK(cudaGetLastError());
            thrust::inclusive_scan(rmm::exec_policy_nosync(streamView(), gpu::memoryResource()), st.degree.begin(),
                st.degree.end(), st.scan.begin());
            st.total = st.scan.back_element(streamView());
        } else {
            st.total = 0;
        }
        st.position = 0;
    }
    const int64_t begin = st.position;
    const int64_t end = std::min(st.total, begin + std::max<int64_t>(1, ctx.chunkRows));
    const int64_t m = end - begin;
    st.position = end;
    const bool withRel = schema_.size() == child().schema().size() + 2;
    rmm::device_uvector<int32_t> parent(m, streamView());
    rmm::device_uvector<int64_t> dst(m, streamView());
    rmm::device_uvector<int64_t> rel(withRel ? m : 0, streamView());
    auto srcCol = st.input->table->view().column(columnIndex(*st.input, srcColumn_));
    expandKernel<<<(m + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(
        srcCol.data<int64_t>(), st.scan.data(), st.degree.data(), st.input->numRows(), begin, end,
        set, parent.data(), dst.data(), withRel ? rel.data() : nullptr);
    GG_CUDA_CHECK(cudaGetLastError());
    auto parentCol = std::make_unique<cudf::column>(std::move(parent), rmm::device_buffer{}, 0);
    auto gathered = gatherTable(st.input->table->view(), parentCol->view());
    auto columns = gathered->release();
    columns.push_back(std::make_unique<cudf::column>(std::move(dst), rmm::device_buffer{}, 0));
    if (withRel) {
        columns.push_back(std::make_unique<cudf::column>(std::move(rel), rmm::device_buffer{}, 0));
    }
    auto table = std::make_unique<cudf::table>(std::move(columns));
    if (neighborMask_ && neighborMask_->ready()) {
        auto keep = neighborMask_->test(table->view().column(static_cast<cudf::size_type>(child().schema().size())));
        table = cudf::apply_retention_mask(table->view(), keep->view(), gpu::stream());
    }
    return output(std::move(table));
}

std::optional<FactorizedChunk> Extend::nextFactorizedImpl(ExecContext& ctx) {
    auto& st = *factorized_;
    while (!st.input || !st.expansion || st.position >= st.expansion->total) {
        st.input = pullFactorized(0, ctx);
        if (!st.input) {
            return std::nullopt;
        }
        st.expansion = std::make_shared<Expansion>();
        auto& e = *st.expansion;
        st.position = 0;
        st.input->last().ensureFilled();
        e.sources = st.input->columnAtLast(srcColumn_);
        e.set = uploadViews(views_, deviceViews_);
        const int64_t n = e.sources->size();
        e.degree.resize(n, streamView());
        e.scan.resize(n, streamView());
        if (e.set.count > 0 && n > 0) {
            auto src = e.sources->view();
            degreeKernel<<<(n + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(src.data<int64_t>(),
                src.nullable() ? src.null_mask() : nullptr, src.offset(), n, e.set, e.degree.data());
            GG_CUDA_CHECK(cudaGetLastError());
            thrust::inclusive_scan(rmm::exec_policy_nosync(streamView(), gpu::memoryResource()), e.degree.begin(),
                e.degree.end(), e.scan.begin());
            e.total = e.scan.back_element(streamView());
        }
    }
    const int64_t begin = st.position;
    const int64_t end = std::min(st.expansion->total, begin + std::max<int64_t>(1, ctx.chunkRows));
    st.position = end;
    auto level = std::make_shared<FactorLevel>();
    level->rows = static_cast<cudf::size_type>(end - begin);
    level->lazy = std::make_shared<ExtendLevel>(st.expansion, begin, end);
    const auto first = child().schema().size();
    level->columns.push_back({schema_.names[first], schema_.types[first], nullptr, DST_SLOT});
    if (schema_.size() == first + 2) {
        level->columns.push_back({schema_.names[first + 1], schema_.types[first + 1], nullptr, REL_SLOT});
    }
    FactorizedChunk out = *st.input;
    out.addLevel(std::move(level));
    if (neighborMask_ && neighborMask_->ready()) {
        auto dst = out.columnAtLast(schema_.names[first]);
        auto keep = neighborMask_->test(dst->view());
        out.applyMask(keep->view(), schema_);
    }
    return out;
}

} // namespace creekdb::processor
