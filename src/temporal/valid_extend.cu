#include "temporal/valid_extend.h"

#include <algorithm>

#include <thrust/scan.h>

#include <cudf/column/column.hpp>
#include <cudf/utilities/bit.hpp>

#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "processor/operator/semi_mask.h"
#include "temporal/detail/device.cuh"
#include "temporal/period.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::gridFor;
using detail::kBlock;
using detail::policy;
using detail::rawStream;

namespace {

constexpr int MAX_VIEWS = 16;

struct DevView {
    int64_t numSources = 0;
    const int64_t* offsets = nullptr;
    const int64_t* indices = nullptr;
    const int64_t* edgeIds = nullptr;
    const int64_t* from = nullptr; // valid time in CSR order; NULLs as +infinity
    const int64_t* to = nullptr;
    uint16_t srcTable = 0, dstTable = 0, relTable = 0;

    __device__ int64_t degreeOf(int64_t id) const {
        if (static_cast<uint16_t>(static_cast<uint64_t>(id) >> 48) != srcTable) {
            return 0;
        }
        const int64_t o = id & processor::INTERNAL_ID_OFFSET_MASK;
        return o >= 0 && o < numSources ? offsets[o + 1] - offsets[o] : 0;
    }
};

struct DevViews {
    DevView views[MAX_VIEWS];
    int count = 0;
};

// The rule on a rel's [vf, vt), written like the predicate it stands for (temporal/period.h).
struct DevCheck {
    ValidTimeCheck kind;
    int64_t a, b; // AT: t = a; else the period [a, b)

    __device__ bool accepts(int64_t vf, int64_t vt) const {
        if (vf == INT64_MAX) { // a NULL start is never valid
            return false;
        }
        const period_t p{vf, vt};
        switch (kind) {
        case ValidTimeCheck::AT:
            return vf <= a && a < vt;
        case ValidTimeCheck::OVERLAPS:
            return periodOverlaps(p, period_t{a, b});
        case ValidTimeCheck::CONTAINS:
            return periodContains(p, period_t{a, b});
        }
        return false;
    }
};

// Candidate j of [begin, begin + n): which input row, and position in which view.
struct Candidate {
    int64_t row = 0;
    int view = -1;
    int64_t pos = 0;
};

__device__ Candidate candidateAt(const int64_t* src, const int64_t* scan, const int64_t* degree, int64_t rows,
    const DevViews& set, int64_t j) {
    int64_t lo = 0, hi = rows;
    while (lo < hi) { // first row whose inclusive scan exceeds j
        const int64_t mid = lo + (hi - lo) / 2;
        if (scan[mid] > j) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Candidate c;
    c.row = lo;
    int64_t k = j - (scan[lo] - degree[lo]);
    const int64_t id = src[lo];
    const int64_t o = id & processor::INTERNAL_ID_OFFSET_MASK;
    for (int v = 0; v < set.count; ++v) {
        const int64_t d = set.views[v].degreeOf(id);
        if (k < d) {
            c.view = v;
            c.pos = set.views[v].offsets[o] + k;
            return c;
        }
        k -= d;
    }
    return c;
}

__global__ void degreeKernel(const int64_t* src, const cudf::bitmask_type* mask, cudf::size_type maskOffset, int64_t n,
    DevViews set, int64_t* degree) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        int64_t d = 0;
        if (!mask || cudf::bit_is_set(mask, static_cast<cudf::size_type>(i) + maskOffset)) {
            for (int v = 0; v < set.count; ++v) {
                d += set.views[v].degreeOf(src[i]);
            }
        }
        degree[i] = d;
    }
}

// One thread per candidate edge: load-balanced however skewed the degrees are (TM-05).
__global__ void testKernel(const int64_t* src, const int64_t* scan, const int64_t* degree, int64_t rows,
    int64_t begin, int64_t n, DevViews set, DevCheck check, uint8_t* keep) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        const Candidate c = candidateAt(src, scan, degree, rows, set, begin + i);
        const DevView& v = set.views[c.view];
        keep[i] = check.accepts(v.from[c.pos], v.to[c.pos]);
    }
}

__global__ void fillKernel(const int64_t* src, const int64_t* scan, const int64_t* degree, int64_t rows, int64_t begin,
    const int64_t* kept, int64_t n, DevViews set, int32_t* parent, int64_t* dst, int64_t* rel) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        const Candidate c = candidateAt(src, scan, degree, rows, set, begin + kept[i]);
        const DevView& v = set.views[c.view];
        parent[i] = static_cast<int32_t>(c.row);
        dst[i] = (static_cast<int64_t>(v.dstTable) << 48) | v.indices[c.pos];
        if (rel) {
            rel[i] = (static_cast<int64_t>(v.relTable) << 48) | v.edgeIds[c.pos];
        }
    }
}

template<typename T>
std::unique_ptr<cudf::column> columnOf(rmm::device_uvector<T> v) {
    return std::make_unique<cudf::column>(std::move(v), rmm::device_buffer{}, 0);
}

} // namespace

struct ValidTimeExtend::State {
    DevViews set;
    std::vector<std::shared_ptr<const void>> owners;
    DevCheck check{ValidTimeCheck::AT, 0, 0};
    bool none = false; // the time is NULL: no row passes
    std::optional<Chunk> input;
    rmm::device_uvector<int64_t> degree = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> scan = deviceVector<int64_t>(0);
    int64_t total = 0;
    int64_t position = 0;
};

ValidTimeExtend::ValidTimeExtend(processor::OperatorPtr child, std::string srcColumn,
    std::vector<processor::AdjacencySpec> specs, std::string dstName, std::string relName, ValidTimeCheck check,
    processor::ExprPtr arg, LogicalType argType, std::string label)
    : PhysicalOperator(children(std::move(child))), srcColumn_(std::move(srcColumn)), specs_(std::move(specs)),
      check_(check), arg_(std::move(arg)), argType_(std::move(argType)), label_(std::move(label)) {
    if (specs_.size() > MAX_VIEWS) {
        throw NotImplementedException("extend over more than 16 adjacency views");
    }
    schema_ = this->child().schema();
    schema_.add(dstName, TypeID::INTERNAL_ID);
    if (!relName.empty()) {
        schema_.add(relName, TypeID::INTERNAL_ID);
    }
}

ValidTimeExtend::~ValidTimeExtend() = default;

std::string ValidTimeExtend::details() const {
    const char* kind = check_ == ValidTimeCheck::AT ? " AT " : check_ == ValidTimeCheck::OVERLAPS ? " DURING " : " THROUGHOUT ";
    return srcColumn_ + " -> " + schema_.names[child().schema().size()] + " via " + label_ + kind + arg_->toString();
}

processor::OperatorPtr ValidTimeExtend::clonePipeline() const {
    const auto first = child().schema().size();
    return std::make_unique<ValidTimeExtend>(child().clonePipeline(), srcColumn_, specs_, schema_.names[first],
        schema_.size() == first + 2 ? schema_.names[first + 1] : std::string(), check_, arg_, argType_, label_);
}

void ValidTimeExtend::openImpl(processor::ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    state_ = std::make_unique<State>();
    auto& st = *state_;
    const auto& reader = *ctx.reader;
    for (const auto& spec : specs_) {
        auto topology = processor::resolveTopology(reader, spec);
        auto times = reader.validTimesInCsrOrder(spec.connection, spec.backward);
        if (!times) {
            throw InternalException("ValidTimeExtend over a table without valid time");
        }
        const auto csr = spec.backward ? topology->backward.view() : topology->forward.view();
        DevView& v = st.set.views[st.set.count++];
        v.numSources = csr.numSources;
        v.offsets = csr.offsets;
        v.indices = csr.indices;
        v.edgeIds = csr.edgeIds;
        v.from = times->view().column(0).data<int64_t>();
        v.to = times->view().column(1).data<int64_t>();
        v.srcTable = spec.srcTable;
        v.dstTable = spec.dstTable;
        v.relTable = spec.connection;
        st.owners.push_back(std::move(topology));
        st.owners.push_back(std::move(times));
    }
    // The constant or parameter, once.
    auto value = arg_->evaluateView(cudf::table_view{}, 1, processor::Schema{}, ctx);
    const Value host = processor::copyColumnToHost(value->view(), argType_).at(0);
    st.check.kind = check_;
    if (host.isNull()) {
        st.none = true;
    } else if (check_ == ValidTimeCheck::AT) {
        st.check.a = host.get<int64_t>();
    } else {
        st.check.a = host.children()[0].get<int64_t>();
        // PERIOD's +infinity is the end's NULL on the host.
        st.check.b = host.children()[1].isNull() ? PERIOD_POS_INF : host.children()[1].get<int64_t>();
    }
    gpu::stream().sync();
}

void ValidTimeExtend::closeImpl() {
    state_.reset();
    PhysicalOperator::closeImpl();
}

std::optional<Chunk> ValidTimeExtend::nextImpl(processor::ExecContext& ctx) {
    auto& st = *state_;
    const int64_t chunk = std::max<int64_t>(1, ctx.chunkRows);
    while (true) {
        while (!st.input || st.position >= st.total) {
            st.input = child().next(ctx);
            if (!st.input) {
                return std::nullopt;
            }
            st.position = 0;
            st.total = 0;
            if (st.none) {
                continue;
            }
            const int64_t n = st.input->numRows();
            auto srcCol = st.input->table->view().column(processor::columnIndex(*st.input, srcColumn_));
            st.degree = deviceVector<int64_t>(n);
            st.scan = deviceVector<int64_t>(n);
            degreeKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(srcCol.data<int64_t>(), srcCol.nullable() ? srcCol.null_mask() : nullptr,
                srcCol.offset(), n, st.set, st.degree.data());
            detail::checkLaunch();
            thrust::inclusive_scan(policy(), st.degree.begin(), st.degree.end(), st.scan.begin());
            st.total = n > 0 ? st.scan.back_element(gpu::stream()) : 0;
        }
        const int64_t begin = st.position;
        const int64_t candidates = std::min(st.total - begin, chunk);
        st.position = begin + candidates;
        auto srcCol = st.input->table->view().column(processor::columnIndex(*st.input, srcColumn_));
        const int64_t rows = st.input->numRows();
        auto keep = deviceVector<uint8_t>(candidates);
        testKernel<<<gridFor(candidates), kBlock, 0, rawStream()>>>(srcCol.data<int64_t>(), st.scan.data(), st.degree.data(),
            rows, begin, candidates, st.set, st.check, keep.data());
        detail::checkLaunch();
        auto kept = detail::keptPositions(keep);
        const int64_t m = static_cast<int64_t>(kept.size());
        if (m == 0) {
            continue;
        }
        const bool withRel = schema_.size() == child().schema().size() + 2;
        auto parent = deviceVector<int32_t>(m);
        auto dst = deviceVector<int64_t>(m);
        auto rel = deviceVector<int64_t>(withRel ? m : 0);
        fillKernel<<<gridFor(m), kBlock, 0, rawStream()>>>(srcCol.data<int64_t>(), st.scan.data(), st.degree.data(), rows, begin,
            kept.data(), m, st.set, parent.data(), dst.data(), withRel ? rel.data() : nullptr);
        detail::checkLaunch();
        auto parentCol = columnOf(std::move(parent));
        auto columns = processor::gatherTable(st.input->table->view(), parentCol->view())->release();
        columns.push_back(columnOf(std::move(dst)));
        if (withRel) {
            columns.push_back(columnOf(std::move(rel)));
        }
        return output(std::make_unique<cudf::table>(std::move(columns)));
    }
}

} // namespace creekdb::temporal
