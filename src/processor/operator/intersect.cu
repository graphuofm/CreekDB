#include "processor/operator/intersect.h"

#include <algorithm>

#include <cudf/column/column.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

#include "common/gpu.h"
#include "creekdb/exception.h"
#include "graph/csr.h"

namespace creekdb::processor {

namespace {

constexpr int BLOCK = 256;

struct ArmView {
    graph::CsrView csr;
    const int64_t* source;
    const cudf::bitmask_type* nulls;
    int64_t nullOffset;
    uint16_t srcTable;
    uint16_t relTable;
};

struct ArmSet {
    ArmView arms[Intersect::MAX_ARMS];
    int count;
    uint16_t dstTable;
};

// Adjacency of an arm's node at row i: list [begin, begin + length); length 0 when the row has none.
__device__ inline void listOf(const ArmView& arm, int64_t i, int64_t& begin, int64_t& length) {
    begin = 0;
    length = 0;
    if (arm.nulls && !cudf::bit_is_set(arm.nulls, static_cast<cudf::size_type>(i + arm.nullOffset))) {
        return;
    }
    const int64_t id = arm.source[i];
    if (static_cast<uint16_t>(static_cast<uint64_t>(id) >> 48) != arm.srcTable) {
        return;
    }
    const int64_t o = id & INTERNAL_ID_OFFSET_MASK;
    if (o < 0 || o >= arm.csr.numSources) {
        return;
    }
    begin = arm.csr.offsets[o];
    length = arm.csr.offsets[o + 1] - begin;
}

__device__ inline int64_t lowerBound(const int64_t* v, int64_t begin, int64_t end, int64_t key) {
    while (begin < end) {
        const int64_t mid = begin + (end - begin) / 2;
        if (v[mid] < key) {
            begin = mid + 1;
        } else {
            end = mid;
        }
    }
    return begin;
}

__device__ inline int64_t upperBound(const int64_t* v, int64_t begin, int64_t end, int64_t key) {
    while (begin < end) {
        const int64_t mid = begin + (end - begin) / 2;
        if (v[mid] <= key) {
            begin = mid + 1;
        } else {
            end = mid;
        }
    }
    return begin;
}

// Per input row: the length of its shortest list and which arm has it.
__global__ void shortestListKernel(int64_t n, ArmSet set, int64_t* candidates, uint8_t* shortest) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int64_t best = 0;
    uint8_t arm = 0;
    for (int a = 0; a < set.count; a++) {
        int64_t begin, length;
        listOf(set.arms[a], i, begin, length);
        if (a == 0 || length < best) {
            best = length;
            arm = static_cast<uint8_t>(a);
        }
    }
    candidates[i] = best;
    shortest[i] = arm;
}

// Row of candidate c (first row whose inclusive scan exceeds c).
__device__ inline int64_t rowOfPosition(const int64_t* scan, int64_t n, int64_t c) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (scan[mid] > c) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

// Per candidate in [first, first + m): output rows it gives = product over the other arms of how
// many times its neighbor occurs in their lists.
__global__ void countMatchesKernel(int64_t first, int64_t m, int64_t rows, const int64_t* candidateScan,
    const int64_t* candidates, const uint8_t* shortest, ArmSet set, int64_t* counts) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= m) {
        return;
    }
    const int64_t c = first + i;
    const int64_t row = rowOfPosition(candidateScan, rows, c);
    const int s = shortest[row];
    int64_t begin, length;
    listOf(set.arms[s], row, begin, length);
    const int64_t k = c - (candidateScan[row] - candidates[row]);
    const int64_t w = set.arms[s].csr.indices[begin + k];
    int64_t product = 1;
    for (int a = 0; a < set.count && product > 0; a++) {
        if (a == s) {
            continue;
        }
        int64_t b, l;
        listOf(set.arms[a], row, b, l);
        const auto* v = set.arms[a].csr.indices;
        product *= upperBound(v, b, b + l, w) - lowerBound(v, b, b + l, w);
    }
    counts[i] = product;
}

struct RelPointers {
    int64_t* rel[Intersect::MAX_ARMS];
};

// One thread per output row in [begin, end).
__global__ void fillKernel(int64_t begin, int64_t end, int64_t firstCandidate, int64_t m, const int64_t* countScan,
    const int64_t* counts, int64_t rows, const int64_t* candidateScan, const int64_t* candidates,
    const uint8_t* shortest, ArmSet set, int32_t* parent, int64_t* dst, RelPointers rels) {
    const int64_t j = begin + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= end) {
        return;
    }
    const int64_t ci = rowOfPosition(countScan, m, j);
    int64_t rest = j - (countScan[ci] - counts[ci]);
    const int64_t c = firstCandidate + ci;
    const int64_t row = rowOfPosition(candidateScan, rows, c);
    const int s = shortest[row];
    int64_t own, length;
    listOf(set.arms[s], row, own, length);
    const int64_t position = own + (c - (candidateScan[row] - candidates[row]));
    const int64_t w = set.arms[s].csr.indices[position];
    parent[j - begin] = static_cast<int32_t>(row);
    dst[j - begin] = (static_cast<int64_t>(set.dstTable) << 48) | w;
    for (int a = 0; a < set.count; a++) {
        int64_t p = position;
        if (a != s) {
            int64_t b, l;
            listOf(set.arms[a], row, b, l);
            const auto* v = set.arms[a].csr.indices;
            const int64_t low = lowerBound(v, b, b + l, w);
            const int64_t range = upperBound(v, b, b + l, w) - low;
            p = low + rest % range;
            rest /= range;
        }
        const auto& csr = set.arms[a].csr;
        rels.rel[a][j - begin] =
            (static_cast<int64_t>(set.arms[a].relTable) << 48) | (csr.edgeIds ? csr.edgeIds[p] : p);
    }
}

cuda::stream_ref streamView() {
    return gpu::stream();
}

Schema intersectSchema(const Schema& in, const std::vector<IntersectArm>& arms, const std::string& dstName) {
    Schema s = in;
    s.add(dstName, TypeID::INTERNAL_ID);
    for (const auto& a : arms) {
        s.add(a.relName, TypeID::INTERNAL_ID);
    }
    return s;
}

// Candidates per counting pass: enough to fill several chunks without holding all of them.
constexpr int64_t CANDIDATES_PER_CHUNK = 4;

} // namespace

struct Intersect::State {
    std::vector<std::shared_ptr<const graph::Topology>> topologies;
    std::vector<AdjacencyView> views;
    std::optional<FactorizedChunk> input;
    std::vector<std::shared_ptr<cudf::column>> sources;
    ArmSet set{};
    rmm::device_uvector<int64_t> candidates{0, streamView()};
    rmm::device_uvector<int64_t> candidateScan{0, streamView()};
    rmm::device_uvector<uint8_t> shortest{0, streamView()};
    int64_t rows = 0, totalCandidates = 0, nextCandidate = 0;
    // Current pass over candidates.
    rmm::device_uvector<int64_t> counts{0, streamView()};
    rmm::device_uvector<int64_t> countScan{0, streamView()};
    int64_t passFirst = 0, passSize = 0, passTotal = 0, passPosition = 0;
};

Intersect::Intersect(OperatorPtr child, std::vector<IntersectArm> arms, std::string dstName)
    : PhysicalOperator(children(std::move(child))), arms_(std::move(arms)), dstName_(std::move(dstName)) {
    if (arms_.size() < 2 || arms_.size() > MAX_ARMS) {
        throw InternalException("intersect needs 2 to 8 arms");
    }
    schema_ = intersectSchema(this->child().schema(), arms_, dstName_);
}

Intersect::~Intersect() = default;

void Intersect::addArm(IntersectArm arm) {
    if (arms_.size() >= MAX_ARMS) {
        throw InternalException("intersect needs 2 to 8 arms");
    }
    schema_.add(arm.relName, TypeID::INTERNAL_ID);
    arms_.push_back(std::move(arm));
}

std::string Intersect::details() const {
    std::string s = dstName_ + " from ";
    for (size_t i = 0; i < arms_.size(); i++) {
        s += (i ? ", " : "") + arms_[i].source + " via " + arms_[i].relName;
    }
    return s;
}

void Intersect::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    state_ = std::make_unique<State>();
    for (const auto& arm : arms_) {
        const auto& spec = arm.adjacency;
        auto topology = resolveTopology(*ctx.reader, spec);
        state_->views.push_back({spec.backward ? topology->backward.view() : topology->forward.view(), spec.srcTable,
            spec.dstTable, spec.connection});
        state_->topologies.push_back(std::move(topology));
    }
}

void Intersect::closeImpl() {
    state_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<FactorizedChunk> Intersect::nextFactorizedImpl(ExecContext& ctx) {
    auto& st = *state_;
    auto policy = rmm::exec_policy_nosync(streamView(), gpu::memoryResource());
    const int64_t chunkRows = std::max<int64_t>(1, ctx.chunkRows);
    while (st.passPosition >= st.passTotal) {
        if (!st.input || st.nextCandidate >= st.totalCandidates) {
            st.input = pullFactorized(0, ctx);
            if (!st.input) {
                return std::nullopt;
            }
            st.input->last().ensureFilled();
            st.rows = st.input->rows();
            st.sources.clear();
            st.set = ArmSet{};
            st.set.count = static_cast<int>(arms_.size());
            st.set.dstTable = arms_[0].adjacency.dstTable;
            for (size_t a = 0; a < arms_.size(); a++) {
                auto column = st.input->columnAtLast(arms_[a].source);
                auto view = column->view();
                st.set.arms[a] = {st.views[a].csr, view.data<int64_t>(), view.nullable() ? view.null_mask() : nullptr,
                    view.offset(), st.views[a].srcTable, st.views[a].relTable};
                st.sources.push_back(std::move(column));
            }
            st.candidates.resize(st.rows, streamView());
            st.candidateScan.resize(st.rows, streamView());
            st.shortest.resize(st.rows, streamView());
            shortestListKernel<<<(st.rows + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(st.rows, st.set,
                st.candidates.data(), st.shortest.data());
            GG_CUDA_CHECK(cudaGetLastError());
            thrust::inclusive_scan(policy, st.candidates.begin(), st.candidates.end(), st.candidateScan.begin());
            st.totalCandidates = st.rows > 0 ? st.candidateScan.back_element(streamView()) : 0;
            st.nextCandidate = 0;
            st.passTotal = st.passPosition = 0;
            if (st.totalCandidates == 0) {
                continue;
            }
        }
        // Next pass: count the matches of some candidates.
        ctx.checkInterrupt();
        st.passFirst = st.nextCandidate;
        st.passSize = std::min(st.totalCandidates - st.nextCandidate, CANDIDATES_PER_CHUNK * chunkRows);
        st.nextCandidate += st.passSize;
        st.counts.resize(st.passSize, streamView());
        st.countScan.resize(st.passSize, streamView());
        countMatchesKernel<<<(st.passSize + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(st.passFirst, st.passSize,
            st.rows, st.candidateScan.data(), st.candidates.data(), st.shortest.data(), st.set, st.counts.data());
        GG_CUDA_CHECK(cudaGetLastError());
        thrust::inclusive_scan(policy, st.counts.begin(), st.counts.end(), st.countScan.begin());
        st.passTotal = st.countScan.back_element(streamView());
        st.passPosition = 0;
    }
    const int64_t begin = st.passPosition;
    const int64_t end = std::min(st.passTotal, begin + chunkRows);
    const int64_t m = end - begin;
    st.passPosition = end;
    rmm::device_uvector<int32_t> parent(m, streamView());
    rmm::device_uvector<int64_t> dst(m, streamView());
    std::vector<rmm::device_uvector<int64_t>> rels;
    RelPointers pointers{};
    for (size_t a = 0; a < arms_.size(); a++) {
        rels.emplace_back(m, streamView());
        pointers.rel[a] = rels.back().data();
    }
    fillKernel<<<(m + BLOCK - 1) / BLOCK, BLOCK, 0, gpu::stream().get()>>>(begin, end, st.passFirst, st.passSize,
        st.countScan.data(), st.counts.data(), st.rows, st.candidateScan.data(), st.candidates.data(),
        st.shortest.data(), st.set, parent.data(), dst.data(), pointers);
    GG_CUDA_CHECK(cudaGetLastError());
    auto level = std::make_shared<FactorLevel>();
    level->rows = static_cast<cudf::size_type>(m);
    level->parent = std::make_shared<cudf::column>(std::move(parent), rmm::device_buffer{}, 0);
    const size_t first = child().schema().size();
    level->columns.push_back({schema_.names[first], schema_.types[first],
        std::make_shared<cudf::column>(std::move(dst), rmm::device_buffer{}, 0)});
    for (size_t a = 0; a < arms_.size(); a++) {
        level->columns.push_back({schema_.names[first + 1 + a], schema_.types[first + 1 + a],
            std::make_shared<cudf::column>(std::move(rels[a]), rmm::device_buffer{}, 0)});
    }
    FactorizedChunk out = *st.input;
    out.addLevel(std::move(level));
    return out;
}

std::optional<Chunk> Intersect::nextImpl(ExecContext& ctx) {
    auto chunk = nextFactorizedImpl(ctx);
    if (!chunk) {
        return std::nullopt;
    }
    return chunk->flatten(schema_);
}

} // namespace creekdb::processor
