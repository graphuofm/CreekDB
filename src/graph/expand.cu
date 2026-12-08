#include "graph/expand.h"

#include <thrust/copy.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"

namespace creekdb::graph {

using detail::deviceVector;

namespace {

struct RowParams {
    const int64_t* sources;
    const uint32_t* sourceNulls;
    int64_t numRows;
    CsrView forward;
    CsrView backward;
    bool useForward;
    bool useBackward;
    int32_t fromTable;
    int32_t toTable;
};

// Per row: local vertex in the forward / backward CSR (or -1) and the candidate count.
__global__ void rowDegrees(RowParams p, int64_t* forwardVertex, int64_t* backwardVertex,
    int64_t* forwardDegree, int64_t* degree) {
    GG_GRID_STRIDE(r, p.numRows) {
        int64_t fv = -1, bv = -1, fd = 0, bd = 0;
        bool valid = p.sourceNulls == nullptr || ((p.sourceNulls[r >> 5] >> (r & 31)) & 1u);
        if (valid) {
            int64_t id = p.sources[r];
            int64_t offset = internalIdOffset(id);
            bool fromOk = true, toOk = true;
            if (p.fromTable >= 0) {
                uint32_t table = internalIdTable(id);
                fromOk = table == static_cast<uint32_t>(p.fromTable);
                toOk = table == static_cast<uint32_t>(p.toTable);
            }
            if (p.useForward && fromOk && offset < p.forward.numSources) {
                fv = offset;
                fd = p.forward.degree(offset);
            }
            if (p.useBackward && toOk && offset < p.backward.numSources) {
                bv = offset;
                bd = p.backward.degree(offset);
            }
        }
        forwardVertex[r] = fv;
        backwardVertex[r] = bv;
        forwardDegree[r] = fd;
        degree[r] = fd + bd;
    }
}

struct ExpandParams {
    CsrView forward;
    CsrView backward;
    const int64_t* prefix; // numRows + 1
    int64_t numRows;
    const int64_t* forwardVertex;
    const int64_t* backwardVertex;
    const int64_t* forwardDegree;
    MaskView edgeMask;
    MaskView edgeMaskBackward;
    MaskView neighborMask;
    int32_t fromTable;
    int32_t toTable;
    int32_t relTable;
};

struct ExpandWriter {
    ExpandParams p;
    int64_t begin; // first candidate of this piece
    int32_t* rowOut;
    int64_t* neighborOut;
    int64_t* edgeOut;
    uint8_t* forwardOut; // may be null
    uint8_t* keepOut;    // may be null when no mask is active

    __device__ void operator()(int64_t candidate, int64_t row, int64_t rank) const {
        int64_t out = candidate - begin;
        int64_t fd = p.forwardDegree[row];
        bool isForward = rank < fd;
        int64_t position, neighbor, edge;
        int32_t neighborTable;
        if (isForward) {
            position = p.forward.offsets[p.forwardVertex[row]] + rank;
            neighbor = p.forward.indices[position];
            edge = p.forward.edgeIds[position];
            neighborTable = p.toTable;
        } else {
            position = p.backward.offsets[p.backwardVertex[row]] + (rank - fd);
            neighbor = p.backward.indices[position];
            edge = p.backward.edgeIds[position];
            neighborTable = p.fromTable;
        }
        if (keepOut != nullptr) {
            const MaskView& edges = isForward || !p.edgeMaskBackward.active() ? p.edgeMask : p.edgeMaskBackward;
            keepOut[out] = edges.test(edge) && p.neighborMask.test(neighbor);
        }
        rowOut[out] = static_cast<int32_t>(row);
        neighborOut[out] = p.fromTable >= 0 ? makeInternalId(neighborTable, neighbor) : neighbor;
        if (edgeOut != nullptr) {
            edgeOut[out] = p.relTable >= 0 ? makeInternalId(p.relTable, edge) : edge;
        }
        if (forwardOut != nullptr) {
            forwardOut[out] = isForward ? 1 : 0;
        }
    }
};

std::unique_ptr<cudf::column> int64Column(rmm::device_uvector<int64_t>&& v) {
    auto size = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, size,
        v.release(), rmm::device_buffer{}, 0);
}

} // namespace

struct Expander::State {
    CsrView forward, backward;
    ExpandOptions options;
    rmm::device_uvector<int64_t> forwardVertex = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> backwardVertex = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> forwardDegree = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> degree = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> prefix = deviceVector<int64_t>(0);
    int64_t numRows = 0;
};

Expander::Expander(const CsrView& forward, const CsrView& backward, cudf::column_view sources,
    const ExpandOptions& options)
    : state_(std::make_unique<State>()) {
    if (sources.type().id() != cudf::type_id::INT64) {
        throw RuntimeException("expand: sources must be INT64 (offsets or INTERNAL_ID)");
    }
    if (options.fromTable >= 0 && options.toTable < 0) {
        throw RuntimeException("expand: toTable must be set together with fromTable");
    }
    auto& s = *state_;
    s.forward = forward;
    s.backward = backward;
    s.options = options;
    s.numRows = sources.size();
    s.forwardVertex = deviceVector<int64_t>(s.numRows);
    s.backwardVertex = deviceVector<int64_t>(s.numRows);
    s.forwardDegree = deviceVector<int64_t>(s.numRows);
    s.degree = deviceVector<int64_t>(s.numRows);
    s.prefix = deviceVector<int64_t>(s.numRows + 1);
    RowParams p;
    p.sources = sources.data<int64_t>();
    p.sourceNulls = sources.nullable() ? sources.null_mask() : nullptr;
    if (p.sourceNulls != nullptr && sources.offset() != 0) {
        throw RuntimeException("expand: sliced nullable source columns are not supported");
    }
    p.numRows = s.numRows;
    p.forward = forward;
    p.backward = backward;
    p.useForward = options.direction != Direction::BACKWARD;
    p.useBackward = options.direction != Direction::FORWARD;
    p.fromTable = options.fromTable;
    p.toTable = options.toTable;
    if (s.numRows > 0) {
        rowDegrees<<<detail::gridFor(s.numRows), detail::kBlock, 0, detail::stream().get()>>>(p,
            s.forwardVertex.data(), s.backwardVertex.data(), s.forwardDegree.data(),
            s.degree.data());
        detail::checkLaunch();
    }
    total_ = detail::exclusiveScanWithTotal(s.degree.data(), s.prefix.data(), s.numRows);
}

Expander::~Expander() = default;
Expander::Expander(Expander&&) noexcept = default;

std::unique_ptr<cudf::column> Expander::degrees() const {
    auto copy = deviceVector<int64_t>(state_->numRows);
    if (state_->numRows > 0) {
        GG_CUDA_CHECK(cudaMemcpyAsync(copy.data(), state_->degree.data(),
            state_->numRows * sizeof(int64_t), cudaMemcpyDeviceToDevice, detail::stream().get()));
    }
    return int64Column(std::move(copy));
}

ExpandResult Expander::next(int64_t maxCandidates) {
    auto& s = *state_;
    int64_t limit = std::min<int64_t>(maxCandidates, std::numeric_limits<int32_t>::max());
    if (limit <= 0) {
        throw RuntimeException("expand: maxCandidates must be positive");
    }
    int64_t begin = position_;
    int64_t end = std::min(total_, begin + limit);
    int64_t n = end - begin;
    position_ = end;

    bool masked = s.options.edgeMask.active() || s.options.edgeMaskBackward.active() || s.options.neighborMask.active();
    auto rows = deviceVector<int32_t>(n);
    auto neighbors = deviceVector<int64_t>(n);
    auto edges = deviceVector<int64_t>(s.options.emitEdges ? n : 0);
    auto forwardFlags = deviceVector<uint8_t>(s.options.emitForwardFlag ? n : 0);
    auto keep = deviceVector<uint8_t>(masked ? n : 0);
    if (n > 0) {
        ExpandParams p;
        p.forward = s.forward;
        p.backward = s.backward;
        p.prefix = s.prefix.data();
        p.numRows = s.numRows;
        p.forwardVertex = s.forwardVertex.data();
        p.backwardVertex = s.backwardVertex.data();
        p.forwardDegree = s.forwardDegree.data();
        p.edgeMask = s.options.edgeMask;
        p.edgeMaskBackward = s.options.edgeMaskBackward;
        p.neighborMask = s.options.neighborMask;
        p.fromTable = s.options.fromTable;
        p.toTable = s.options.toTable;
        p.relTable = s.options.relTable;
        ExpandWriter writer{p, begin, rows.data(), neighbors.data(),
            s.options.emitEdges ? edges.data() : nullptr,
            s.options.emitForwardFlag ? forwardFlags.data() : nullptr,
            masked ? keep.data() : nullptr};
        detail::forEachSegmentItem(s.prefix.data(), s.numRows, begin, end, writer);
    }
    if (masked && n > 0) {
        // Keep the candidates that pass, in order.
        auto kept = deviceVector<int64_t>(n);
        const uint8_t* kp = keep.data();
        auto counting = thrust::make_counting_iterator<int64_t>(0);
        auto end = thrust::copy_if(detail::policy(), counting, counting + n, kept.begin(),
            [=] __device__(int64_t i) -> bool { return kp[i] != 0; });
        int64_t m = end - kept.begin();
        auto compact = [&](auto& v) {
            using T = typename std::decay_t<decltype(v)>::value_type;
            if (v.size() == 0) return;
            auto out = deviceVector<T>(m);
            thrust::gather(detail::policy(), kept.begin(), kept.begin() + m, v.begin(),
                out.begin());
            v = std::move(out);
        };
        compact(rows);
        compact(neighbors);
        compact(edges);
        compact(forwardFlags);
    }
    ExpandResult result;
    auto size = static_cast<cudf::size_type>(rows.size());
    result.row = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, size,
        rows.release(), rmm::device_buffer{}, 0);
    result.neighbor = int64Column(std::move(neighbors));
    if (s.options.emitEdges) {
        result.edge = int64Column(std::move(edges));
    }
    if (s.options.emitForwardFlag) {
        result.forward = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8},
            size, forwardFlags.release(), rmm::device_buffer{}, 0);
    }
    return result;
}

ExpandResult expand(const CsrView& forward, const CsrView& backward, cudf::column_view sources,
    const ExpandOptions& options) {
    Expander expander(forward, backward, sources, options);
    if (expander.numCandidates() > std::numeric_limits<int32_t>::max()) {
        throw RuntimeException("expand: result exceeds 2^31 - 1 rows; use Expander::next");
    }
    return expander.next();
}

} // namespace creekdb::graph
