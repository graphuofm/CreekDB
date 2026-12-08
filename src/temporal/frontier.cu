#include "temporal/frontier.h"
#include "processor/exec_context.h"

#include <algorithm>
#include <cmath>
#include <functional>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/find.h>
#include <thrust/for_each.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/logical.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <cudf/column/column.hpp>
#include <cudf/types.hpp>

#include "creekdb/exception.h"
#include "temporal/counter_rng.h"
#include "temporal/detail/device.cuh"

namespace creekdb::temporal {

using detail::checkLaunch;
using detail::deviceVector;
using detail::gridFor;
using detail::kBlock;
using detail::policy;
using detail::rawStream;

// ---- Frontier ------------------------------------------------------------------------------

namespace {

template<typename T>
rmm::device_uvector<T> column(int64_t n, bool present) {
    return deviceVector<T>(present ? n : 0);
}

// Bytes of one frontier row.
int64_t rowWidth(const FrontierLayout& l) {
    int64_t w = 4 + 4 + 8 + 4 + 8; // q, v, tau, hop, e
    w += l.annotation ? 8 : 0;
    w += l.parent ? 4 + 8 : 0;
    for (int s = 0; s < NUM_SLOTS; ++s) {
        w += (l.slots >> s) & 1 ? 8 : 0;
    }
    return w;
}

template<typename T>
void copyInto(T* dst, const T* src, int64_t n) {
    if (n > 0) {
        detail::charge(n * static_cast<int64_t>(sizeof(T)), n * static_cast<int64_t>(sizeof(T)));
        GG_CUDA_CHECK(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToDevice, rawStream()));
    }
}

} // namespace

Frontier::Frontier(int64_t n, FrontierLayout layout)
    : q(deviceVector<int32_t>(n)), v(deviceVector<int32_t>(n)), tau(deviceVector<int64_t>(n)),
      hop(deviceVector<int32_t>(n)), e(deviceVector<int64_t>(n)),
      a(column<int64_t>(n, layout.annotation)), pv(column<int32_t>(n, layout.parent)),
      ptau(column<int64_t>(n, layout.parent)), layout_(layout) {
    slot.reserve(NUM_SLOTS);
    for (int s = 0; s < NUM_SLOTS; ++s) {
        slot.push_back(column<int64_t>(n, (layout.slots >> s) & 1));
    }
}

FrontierView Frontier::view() {
    FrontierView f;
    f.n = size();
    f.q = q.data();
    f.v = v.data();
    f.tau = tau.data();
    f.hop = hop.data();
    f.e = e.data();
    f.a = layout_.annotation ? a.data() : nullptr;
    f.pv = layout_.parent ? pv.data() : nullptr;
    f.ptau = layout_.parent ? ptau.data() : nullptr;
    for (int s = 0; s < NUM_SLOTS; ++s) {
        f.slot[s] = ((layout_.slots >> s) & 1) ? slot[s].data() : nullptr;
    }
    return f;
}

Frontier Frontier::copy() const {
    return slice(0, size());
}

Frontier Frontier::gather(const rmm::device_uvector<int64_t>& perm) const {
    Frontier out(static_cast<int64_t>(perm.size()), layout_);
    auto g = [&](auto& dst, const auto& src) {
        if (src.size() && perm.size()) {
            dst = detail::gather(src.data(), perm);
        }
    };
    g(out.q, q);
    g(out.v, v);
    g(out.tau, tau);
    g(out.hop, hop);
    g(out.e, e);
    g(out.a, a);
    g(out.pv, pv);
    g(out.ptau, ptau);
    for (int s = 0; s < NUM_SLOTS; ++s) {
        g(out.slot[s], slot[s]);
    }
    return out;
}

Frontier Frontier::slice(int64_t begin, int64_t end) const {
    const int64_t n = end - begin;
    Frontier out(n, layout_);
    auto c = [&](auto& dst, const auto& src) {
        if (src.size()) {
            copyInto(dst.data(), src.data() + begin, n);
        }
    };
    c(out.q, q);
    c(out.v, v);
    c(out.tau, tau);
    c(out.hop, hop);
    c(out.e, e);
    c(out.a, a);
    c(out.pv, pv);
    c(out.ptau, ptau);
    for (int s = 0; s < NUM_SLOTS; ++s) {
        c(out.slot[s], slot[s]);
    }
    return out;
}

Frontier Frontier::concat(const std::vector<const Frontier*>& parts, FrontierLayout layout) {
    int64_t n = 0;
    for (auto* p : parts) {
        if (!(p->layout() == layout)) {
            throw InternalException("frontier concat: different layouts");
        }
        n += p->size();
    }
    Frontier out(n, layout);
    int64_t at = 0;
    for (auto* p : parts) {
        const int64_t m = p->size();
        auto c = [&](auto& dst, const auto& src) {
            if (src.size()) {
                copyInto(dst.data() + at, src.data(), m);
            }
        };
        c(out.q, p->q);
        c(out.v, p->v);
        c(out.tau, p->tau);
        c(out.hop, p->hop);
        c(out.e, p->e);
        c(out.a, p->a);
        c(out.pv, p->pv);
        c(out.ptau, p->ptau);
        for (int s = 0; s < NUM_SLOTS; ++s) {
            c(out.slot[s], p->slot[s]);
        }
        at += m;
    }
    return out;
}

std::vector<std::string> Frontier::columnNames() const {
    std::vector<std::string> names{"q", "v", "tau", "hop", "e"};
    if (layout_.annotation) {
        names.push_back("a");
    }
    if (layout_.parent) {
        names.push_back("pv");
        names.push_back("ptau");
    }
    for (int s = 0; s < NUM_SLOTS; ++s) {
        if ((layout_.slots >> s) & 1) {
            names.push_back("p" + std::to_string(s + 1));
        }
    }
    return names;
}

std::unique_ptr<cudf::table> Frontier::toTable() const {
    std::vector<std::unique_ptr<cudf::column>> cols;
    auto add = [&](const auto& src, cudf::type_id type) {
        using T = typename std::decay_t<decltype(src)>::value_type;
        auto copy = deviceVector<T>(src.size());
        copyInto(copy.data(), src.data(), static_cast<int64_t>(src.size()));
        cols.push_back(std::make_unique<cudf::column>(cudf::data_type{type},
            static_cast<cudf::size_type>(src.size()), copy.release(), rmm::device_buffer{}, 0));
    };
    add(q, cudf::type_id::INT32);
    add(v, cudf::type_id::INT32);
    add(tau, cudf::type_id::INT64);
    add(hop, cudf::type_id::INT32);
    add(e, cudf::type_id::INT64);
    if (layout_.annotation) {
        add(a, cudf::type_id::INT64);
    }
    if (layout_.parent) {
        add(pv, cudf::type_id::INT32);
        add(ptau, cudf::type_id::INT64);
    }
    for (int s = 0; s < NUM_SLOTS; ++s) {
        if ((layout_.slots >> s) & 1) {
            add(slot[s], cudf::type_id::INT64);
        }
    }
    return std::make_unique<cudf::table>(std::move(cols));
}

// ---- Seeds ---------------------------------------------------------------------------------

DeviceSeeds::DeviceSeeds() : v(deviceVector<int32_t>(0)), tau(deviceVector<int64_t>(0)) {}

const int64_t* DeviceSeeds::param(const std::string& name) const {
    if (name == "seed_tau") {
        return tau.data();
    }
    for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] == name) {
            return params[i].data();
        }
    }
    return nullptr;
}

namespace {

void checkSeedVertices(const DeviceSeeds& s, int32_t numVertices) {
    if (s.numQueries == 0) {
        return;
    }
    const int32_t* v = s.v.data();
    auto it = thrust::find_if(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(s.numQueries),
        [v, numVertices] __device__(int64_t i) { return v[i] < 0 || v[i] >= numVertices; });
    const int64_t bad = *it == s.numQueries ? -1 : static_cast<int64_t>(*it);
    if (bad >= 0) {
        const int32_t vertex = detail::readValue(v + bad);
        throw RuntimeException("seed " + std::to_string(bad) + ": vertex " +
                               std::to_string(vertex) + " does not exist in the temporal graph");
    }
}

} // namespace

DeviceSeeds uploadSeeds(const SeedTable& seeds, int32_t numVertices) {
    DeviceSeeds d;
    d.numQueries = static_cast<int64_t>(seeds.size());
    d.v = detail::toDevice(seeds.v.data(), seeds.v.size());
    d.tau = detail::toDevice(seeds.tau.data(), seeds.tau.size());
    d.names = seeds.paramNames;
    for (auto& p : seeds.params) {
        d.params.push_back(detail::toDevice(p.data(), p.size()));
    }
    checkSeedVertices(d, numVertices);
    return d;
}

namespace {

template<typename From, typename To>
__global__ void widenKernel(const From* in, To* out, int64_t n) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        out[i] = static_cast<To>(in[i]);
    }
}

template<typename To>
rmm::device_uvector<To> integerColumn(cudf::column_view c, const std::string& name) {
    const int64_t n = c.size();
    auto out = deviceVector<To>(n);
    if (c.null_count() > 0) {
        throw RuntimeException("seed column " + name + " has nulls");
    }
    if (n == 0) {
        return out;
    }
    switch (c.type().id()) {
    case cudf::type_id::INT64:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
        widenKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(c.head<int64_t>() + c.offset(),
            out.data(), n);
        break;
    case cudf::type_id::INT32:
    case cudf::type_id::TIMESTAMP_DAYS:
        widenKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(c.head<int32_t>() + c.offset(),
            out.data(), n);
        break;
    default:
        throw RuntimeException("seed column " + name + " must be an integer, TIMESTAMP or DATE");
    }
    checkLaunch();
    return out;
}

} // namespace

DeviceSeeds seedsFromTable(const cudf::table_view& table, const std::vector<std::string>& names,
    const std::string& seedV, const std::string& seedTau, int32_t numVertices) {
    DeviceSeeds d;
    d.numQueries = table.num_rows();
    bool haveV = false, haveTau = false;
    for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
        const auto& name = names.at(i);
        if (name == seedV) {
            d.v = integerColumn<int32_t>(table.column(i), name);
            haveV = true;
        } else if (name == seedTau) {
            d.tau = integerColumn<int64_t>(table.column(i), name);
            haveTau = true;
        } else {
            d.names.push_back(name);
            d.params.push_back(integerColumn<int64_t>(table.column(i), name));
        }
    }
    if (!haveV || !haveTau) {
        throw RuntimeException("seeds need columns " + seedV + " and " + seedTau);
    }
    checkSeedVertices(d, numVertices);
    return d;
}

namespace {

__global__ void seedKernel(const int32_t* v, const int64_t* tau, FrontierView f) {
    GG_TEMPORAL_GRID_STRIDE(i, f.n) {
        f.q[i] = static_cast<int32_t>(i);
        f.v[i] = v[i];
        f.tau[i] = tau[i];
        f.hop[i] = 0;
        f.e[i] = -1;
        if (f.a) {
            f.a[i] = 1;
        }
        if (f.pv) {
            f.pv[i] = -1;
            f.ptau[i] = 0;
        }
        for (int s = 0; s < NUM_SLOTS; ++s) {
            if (f.slot[s]) {
                f.slot[s][i] = 0;
            }
        }
    }
}

} // namespace

Frontier seedFrontier(const DeviceSeeds& seeds, FrontierLayout layout) {
    Frontier f(seeds.numQueries, layout);
    if (seeds.numQueries > 0) {
        seedKernel<<<gridFor(seeds.numQueries), kBlock, 0, rawStream()>>>(seeds.v.data(),
            seeds.tau.data(), f.view());
        checkLaunch();
    }
    return f;
}

// ---- Device operands -----------------------------------------------------------------------

namespace {

struct DevOperand {
    uint8_t kind = 0; // 0 constant, 1 row column, 2 int32 query column, 3 int64 query column
    uint8_t col = 0;
    int64_t value = 0;
    const int32_t* q32 = nullptr;
    const int64_t* q64 = nullptr;
};

struct DevParam {
    DevOperand base;
    DevOperand plus;
    bool hasPlus = false;
};

struct DevStep {
    TcsrView csr;
    TimeRule rule = TimeRule::FWD;
    bool strict = true;
    bool hasParam = false;
    DevParam param;
    bool hasClip = false;
    DevParam clip;
};

constexpr int MAX_CMPS = 8;
struct DevSelect {
    int n = 0;
    DevOperand lhs[MAX_CMPS];
    DevOperand rhs[MAX_CMPS];
    CmpOp op[MAX_CMPS];
};

__device__ int64_t rowValue(const FrontierView& f, uint8_t col, int64_t i) {
    switch (static_cast<Col>(col)) {
    case Col::Q:
        return f.q[i];
    case Col::V:
        return f.v[i];
    case Col::TAU:
        return f.tau[i];
    case Col::HOP:
        return f.hop[i];
    case Col::E:
        return f.e[i];
    case Col::A:
        return f.a ? f.a[i] : 1;
    case Col::PV:
        return f.pv ? f.pv[i] : -1;
    case Col::PTAU:
        return f.ptau ? f.ptau[i] : 0;
    default: {
        const int s = col - static_cast<int>(Col::SLOT0);
        return f.slot[s] ? f.slot[s][i] : 0;
    }
    }
}

__device__ int64_t evalOperand(const DevOperand& o, const FrontierView& f, int64_t i) {
    switch (o.kind) {
    case 0:
        return o.value;
    case 1:
        return rowValue(f, o.col, i);
    case 2:
        return o.q32[f.q[i]];
    default:
        return o.q64[f.q[i]];
    }
}

__device__ int64_t evalParam(const DevParam& p, const FrontierView& f, int64_t i) {
    const int64_t base = evalOperand(p.base, f, i);
    return p.hasPlus ? saturatingAdd(base, evalOperand(p.plus, f, i)) : base;
}

__device__ TimeWindow stepWindow(const DevStep& s, const FrontierView& f, int64_t i) {
    const int64_t param = s.hasParam ? evalParam(s.param, f, i) : 0;
    TimeWindow w = timeRuleWindow(s.rule, s.strict, param, f.tau[i]);
    if (s.hasClip) {
        const int64_t c = evalParam(s.clip, f, i);
        if (isForwardRule(s.rule)) {
            w.hi = w.hi < c ? w.hi : c;
        } else {
            w.lo = w.lo > c ? w.lo : c;
        }
    }
    return w;
}

__device__ bool compareValues(int64_t l, CmpOp op, int64_t r) {
    switch (op) {
    case CmpOp::EQ:
        return l == r;
    case CmpOp::NE:
        return l != r;
    case CmpOp::LT:
        return l < r;
    case CmpOp::LE:
        return l <= r;
    case CmpOp::GT:
        return l > r;
    case CmpOp::GE:
        return l >= r;
    }
    return false;
}

// Largest i in [0, n) with off[i] <= j (off non-decreasing, off[0] <= j).
__device__ int64_t rowOf(const int64_t* off, int64_t n, int64_t j) {
    int64_t lo = 0, hi = n;
    while (hi - lo > 1) {
        const int64_t m = lo + (hi - lo) / 2;
        if (off[m] <= j) {
            lo = m;
        } else {
            hi = m;
        }
    }
    return lo;
}

DevOperand resolve(const Operand& o, const DeviceSeeds& seeds) {
    DevOperand d;
    switch (o.kind) {
    case Operand::Kind::CONST:
        d.kind = 0;
        d.value = o.value;
        break;
    case Operand::Kind::ROW:
        d.kind = 1;
        d.col = static_cast<uint8_t>(o.col);
        break;
    case Operand::Kind::QUERY:
        if (o.name == "seed_v") {
            d.kind = 2;
            d.q32 = seeds.v.data();
        } else {
            d.kind = 3;
            d.q64 = seeds.param(o.name);
            // ARCH-R4: an empty seed list has empty (null) parameter columns; no query reads them.
            if (!d.q64 && seeds.numQueries > 0) {
                throw RuntimeException("per-query parameter '" + o.name +
                                       "' is not a column of the seeds");
            }
        }
        break;
    }
    return d;
}

DevParam resolve(const Param& p, const DeviceSeeds& seeds) {
    DevParam d;
    d.base = resolve(p.base, seeds);
    if (p.plus) {
        d.plus = resolve(*p.plus, seeds);
        d.hasPlus = true;
    }
    return d;
}

DevStep resolve(const Step& s, const OpContext& ctx) {
    DevStep d;
    d.csr = ctx.graph->get(s.dir).view();
    d.rule = s.rule;
    d.strict = s.strict;
    if (s.param) {
        d.hasParam = true;
        d.param = resolve(*s.param, *ctx.seeds);
    }
    if (s.clip) {
        d.hasClip = true;
        d.clip = resolve(*s.clip, *ctx.seeds);
    }
    return d;
}

// ---- expand (TM-03, TM-05, TM-11) ----------------------------------------------------------

__global__ void rangeKernel(DevStep s, FrontierView in, int64_t* lo, int64_t* cnt) {
    GG_TEMPORAL_GRID_STRIDE(i, in.n) {
        const TimeWindow w = stepWindow(s, in, i);
        int64_t l = 0, h = 0;
        s.csr.range(in.v[i], w, l, h);
        lo[i] = l;
        cnt[i] = h - l;
    }
}

__device__ void writeChild(const FrontierView& in, int64_t i, const TcsrView& csr, int64_t k,
    const FrontierView& out, int64_t j, int costSlot = -1) {
    out.q[j] = in.q[i];
    out.v[j] = csr.nbr[k];
    out.tau[j] = csr.ts[k];
    out.hop[j] = in.hop[i] + 1;
    out.e[j] = csr.eid[k];
    if (out.a) {
        out.a[j] = in.a[i];
    }
    if (out.pv) {
        out.pv[j] = in.v[i];
        out.ptau[j] = in.tau[i];
    }
    for (int s = 0; s < NUM_SLOTS; ++s) {
        if (out.slot[s]) {
            out.slot[s][j] = in.slot[s][i];
        }
    }
    if (costSlot >= 0) {
        const double cost = __longlong_as_double(in.slot[costSlot][i]) +
                            static_cast<double>(csr.w ? csr.w[k] : 1.0f);
        out.slot[costSlot][j] = __double_as_longlong(cost);
    }
}

// One thread per output position: load-balanced however skewed the degrees are (TM-05).
__global__ void expandFillKernel(TcsrView csr, FrontierView in, const int64_t* lo,
    const int64_t* off, FrontierView out, int costSlot) {
    GG_TEMPORAL_GRID_STRIDE(j, out.n) {
        const int64_t i = rowOf(off, in.n, j);
        writeChild(in, i, csr, lo[i] + (j - off[i]), out, j, costSlot);
    }
}

// TM-11: output positions visited in vertex order (perm sorts the rows by v), written to their
// usual place.
__global__ void expandFillGroupedKernel(TcsrView csr, FrontierView in, const int64_t* lo,
    const int64_t* off, const int64_t* perm, const int64_t* goff, FrontierView out, int costSlot) {
    GG_TEMPORAL_GRID_STRIDE(j, out.n) {
        const int64_t r = rowOf(goff, in.n, j);
        const int64_t i = perm[r];
        const int64_t k = j - goff[r];
        writeChild(in, i, csr, lo[i] + k, out, off[i] + k, costSlot);
    }
}

struct Ranges {
    rmm::device_uvector<int64_t> lo;
    rmm::device_uvector<int64_t> cnt;
    rmm::device_uvector<int64_t> off;
    int64_t total = 0;
};

__global__ void windowOfRowKernel(DevStep s, FrontierView in, int64_t* lo, int64_t* hi) {
    GG_TEMPORAL_GRID_STRIDE(i, in.n) {
        const TimeWindow w = stepWindow(s, in, i);
        lo[i] = w.lo;
        hi[i] = w.hi;
    }
}

// TM-13: one search per distinct (vertex, time) bound: rows of any queries with the same start time on
// a vertex share the search of the window's low end, those with the same deadline the high end.
void sharedBound(const FrontierView in, const TcsrView csr, const rmm::device_uvector<int64_t>& bound, bool high,
    int64_t* out, int64_t* searches) {
    const int64_t n = in.n;
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end());
    detail::stableSortPass<int64_t>(bound.data(), perm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(in.v), perm, 0, detail::bitsFor(csr.numVertices));
    auto head = deviceVector<uint8_t>(n);
    const int64_t* pp = perm.data();
    const int32_t* vp = in.v;
    const int64_t* bp = bound.data();
    uint8_t* hd = head.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        hd[i] = i == 0 || vp[pp[i]] != vp[pp[i - 1]] || bp[pp[i]] != bp[pp[i - 1]];
    });
    auto heads = detail::keptPositions(head);
    const int64_t distinct = static_cast<int64_t>(heads.size());
    auto found = deviceVector<int64_t>(distinct);
    const int64_t* hdp = heads.data();
    int64_t* fp = found.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), distinct, [=] __device__(int64_t g) {
        const int64_t row = pp[hdp[g]];
        const int32_t v = vp[row];
        const int64_t t = bp[row];
        int64_t a = csr.rowPtr[v], b = csr.rowPtr[v + 1];
        // First position with ts >= t (low end), or ts > t (high end).
        while (a < b) {
            const int64_t m = a + (b - a) / 2;
            if (high ? csr.ts[m] <= t : csr.ts[m] < t) {
                a = m + 1;
            } else {
                b = m;
            }
        }
        fp[g] = a;
    });
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), distinct, [=] __device__(int64_t g) {
        const int64_t end = g + 1 < distinct ? hdp[g + 1] : n;
        for (int64_t i = hdp[g]; i < end; ++i) {
            out[pp[i]] = fp[g];
        }
    });
    gpu::stream().sync();
    if (searches) {
        *searches += distinct;
    }
}

void sharedRanges(const Frontier& in, const DevStep& s, int64_t* lo, int64_t* cnt, int64_t* searches) {
    const int64_t n = in.size();
    auto wlo = deviceVector<int64_t>(n), whi = deviceVector<int64_t>(n);
    windowOfRowKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(s, in.view(), wlo.data(), whi.data());
    checkLaunch();
    auto first = deviceVector<int64_t>(n), last = deviceVector<int64_t>(n);
    sharedBound(in.view(), s.csr, wlo, false, first.data(), searches);
    sharedBound(in.view(), s.csr, whi, true, last.data(), searches);
    const int64_t* fp = first.data();
    const int64_t* lp = last.data();
    const int64_t* wl = wlo.data();
    const int64_t* wh = whi.data();
    const TcsrView csr = s.csr;
    const int32_t* vp = in.v.data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const bool empty = wl[i] > wh[i] || lp[i] < fp[i];
        lo[i] = empty ? csr.rowPtr[vp[i]] : fp[i];
        cnt[i] = empty ? 0 : lp[i] - fp[i];
    });
    gpu::stream().sync();
}

Ranges computeRanges(const Frontier& in, const DevStep& s, const OpContext& ctx) {
    const int64_t n = in.size();
    Ranges r{deviceVector<int64_t>(n), deviceVector<int64_t>(n), deviceVector<int64_t>(n + 1), 0};
    if (n > 0) {
        // The row's vertex and time, its parameter, rowPtr, two binary searches; lo and cnt.
        detail::charge(n * (4 + 4 + 8 + 8 + 16 + 16 * static_cast<int64_t>(std::log2(1.0 + static_cast<double>(s.csr.numEdges) / std::max<double>(1, s.csr.numVertices)))), n * 16);
        if (ctx.shareRanges) {
            sharedRanges(in, s, r.lo.data(), r.cnt.data(), ctx.segmentSearches);
        } else {
            rangeKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(s, in.view(), r.lo.data(), r.cnt.data());
            checkLaunch();
            if (ctx.segmentSearches) {
                *ctx.segmentSearches += 2 * n; // both ends of each row's window
            }
        }
    }
    r.total = detail::exclusiveScan(r.cnt.data(), r.off.data(), n);
    return r;
}

} // namespace

namespace {

__global__ void windowKernel(DevStep s, FrontierView in, int64_t* lo, int64_t* hi) {
    GG_TEMPORAL_GRID_STRIDE(i, in.n) {
        const TimeWindow w = stepWindow(s, in, i);
        lo[i] = w.lo;
        hi[i] = w.hi;
    }
}

} // namespace

void stepWindows(const Frontier& in, const Step& step, const OpContext& ctx, int64_t* lo,
    int64_t* hi) {
    if (in.size() > 0) {
        windowKernel<<<gridFor(in.size()), kBlock, 0, rawStream()>>>(resolve(step, ctx), in.view(),
            lo, hi);
        checkLaunch();
    }
}

int64_t expandCount(const Frontier& in, const ExpandOp& op, const OpContext& ctx) {
    return computeRanges(in, resolve(op.step, ctx), ctx).total;
}

Frontier expandOp(const Frontier& in, const ExpandOp& op, const OpContext& ctx) {
    const DevStep s = resolve(op.step, ctx);
    auto r = computeRanges(in, s, ctx);
    Frontier out(r.total, in.layout());
    if (r.total == 0) {
        return out;
    }
    {
        // Per output row: the search of its row (log n offsets), the row's lo and offset, the row, the edge; the row.
        const int64_t width = rowWidth(in.layout());
        detail::charge(r.total * (8 * static_cast<int64_t>(std::log2(1.0 + static_cast<double>(in.size()))) + 16 + width + 4 + 8 + 8), r.total * width);
    }
    int costSlot = -1;
    if (op.costSlot) {
        costSlot = static_cast<int>(*op.costSlot) - static_cast<int>(Col::SLOT0);
        if (costSlot < 0 || costSlot >= NUM_SLOTS || !((in.layout().slots >> costSlot) & 1)) {
            throw InternalException("expand: the cost slot is not in the frontier layout");
        }
    }
    if (ctx.groupByVertex) {
        const int64_t n = in.size();
        auto perm = deviceVector<int64_t>(n);
        thrust::sequence(policy(), perm.begin(), perm.end());
        detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(in.v.data()), perm, 0,
            detail::bitsFor(ctx.graph->numVertices()));
        auto gcnt = detail::gather(r.cnt.data(), perm);
        auto goff = deviceVector<int64_t>(n + 1);
        detail::exclusiveScan(gcnt.data(), goff.data(), n);
        expandFillGroupedKernel<<<gridFor(r.total), kBlock, 0, rawStream()>>>(s.csr, in.view(),
            r.lo.data(), r.off.data(), perm.data(), goff.data(), out.view(), costSlot);
    } else {
        expandFillKernel<<<gridFor(r.total), kBlock, 0, rawStream()>>>(s.csr, in.view(),
            r.lo.data(), r.off.data(), out.view(), costSlot);
    }
    checkLaunch();
    return out;
}

// ---- sample (TM-08) ------------------------------------------------------------------------

namespace {

struct DevSample {
    DevStep step;
    Policy policy;
    int32_t k;
    const int32_t* fanouts; // device, or null
    int32_t numFanouts;
    DevOperand rngSeed;
    double lambda;
    const uint8_t* uniform = nullptr; // TM-15: per vertex, its segment's times have one fixed gap
};

__device__ int32_t drawsOf(const DevSample& s, const FrontierView& in, int64_t i) {
    if (!s.fanouts) {
        return s.k;
    }
    const int32_t h = in.hop[i];
    return h >= 0 && h < s.numFanouts ? s.fanouts[h] : 0;
}

__global__ void sampleCountKernel(DevSample s, FrontierView in, int64_t* lo, int64_t* nc,
    int64_t* cnt, int32_t* tooMany) {
    GG_TEMPORAL_GRID_STRIDE(i, in.n) {
        const TimeWindow w = stepWindow(s.step, in, i);
        int64_t l = 0, h = 0;
        s.step.csr.range(in.v[i], w, l, h);
        const int64_t n = h - l;
        const int64_t k = drawsOf(s, in, i);
        lo[i] = l;
        nc[i] = n;
        int64_t c = 0;
        if (n > 0 && k > 0) {
            switch (s.policy) {
            case Policy::LAST:
            case Policy::FIRST:
            case Policy::UNIFORM_NR:
                c = k < n ? k : n;
                break;
            case Policy::UNIFORM:
            case Policy::EXP:
                c = k;
                break;
            }
            // EC-11: the draws address candidates with 32 bits; UNIFORM_NR's Floyd step also needs
            // top + 1 = n to fit (M6).
            if (s.policy != Policy::LAST && s.policy != Policy::FIRST && n >= (int64_t{1} << 32) - 1) {
                atomicExch(tooMany, 1);
                c = 0;
            }
        }
        cnt[i] = c;
    }
}

// |t - tau| exactly: the difference of two int64 always fits uint64 (tau may be -infinity).
__device__ uint64_t timeDistance(int64_t t, int64_t tau) {
    return t >= tau ? static_cast<uint64_t>(t) - static_cast<uint64_t>(tau)
                    : static_cast<uint64_t>(tau) - static_cast<uint64_t>(t);
}

__device__ uint64_t drawKey(const DevSample& s, const FrontierView& in, int64_t i, int64_t j) {
    return sampleKey(evalOperand(s.rngSeed, in, i), in.q[i], in.hop[i], in.v[i], in.tau[i], j);
}

// LAST, FIRST, UNIFORM: one thread per output row.
__global__ void sampleFillKernel(DevSample s, FrontierView in, const int64_t* lo, const int64_t* nc,
    const int64_t* cnt, const int64_t* off, FrontierView out) {
    GG_TEMPORAL_GRID_STRIDE(j, out.n) {
        const int64_t i = rowOf(off, in.n, j);
        const int64_t d = j - off[i];
        int64_t k = 0;
        switch (s.policy) {
        case Policy::LAST:
            k = lo[i] + nc[i] - cnt[i] + d;
            break;
        case Policy::FIRST:
            k = lo[i] + d;
            break;
        default:
            k = lo[i] + pick(drawKey(s, in, i, d), static_cast<uint32_t>(nc[i]));
            break;
        }
        writeChild(in, i, s.step.csr, k, out, j);
    }
}

// UNIFORM_NR (Floyd) and EXP: one thread per input row. scratch has one slot per output row.
__global__ void sampleRowKernel(DevSample s, FrontierView in, const int64_t* lo, const int64_t* nc,
    const int64_t* cnt, const int64_t* off, int64_t* scratch, FrontierView out) {
    GG_TEMPORAL_GRID_STRIDE(i, in.n) {
        const int64_t c = cnt[i];
        if (c == 0) {
            continue;
        }
        const int64_t n = nc[i];
        int64_t* chosen = scratch + off[i];
        if (s.policy == Policy::UNIFORM_NR) {
            const int64_t k = drawsOf(s, in, i);
            if (k >= n) {
                for (int64_t x = 0; x < n; ++x) {
                    chosen[x] = x;
                }
            } else {
                for (int64_t d = 0; d < k; ++d) {
                    const int64_t top = n - k + d;
                    int64_t x = pick(drawKey(s, in, i, d), static_cast<uint32_t>(top + 1));
                    for (int64_t y = 0; y < d; ++y) {
                        if (chosen[y] == x) {
                            x = top;
                            break;
                        }
                    }
                    chosen[d] = x;
                }
                // Candidate order.
                for (int64_t a = 1; a < k; ++a) {
                    const int64_t x = chosen[a];
                    int64_t b = a - 1;
                    while (b >= 0 && chosen[b] > x) {
                        chosen[b + 1] = chosen[b];
                        --b;
                    }
                    chosen[b + 1] = x;
                }
            }
        } else if (s.uniform && s.uniform[in.v[i]] && n >= 2) {
            // TM-15: times at a fixed gap make the weights a geometric sequence: invert its CDF in O(1).
            const int64_t* ts = s.step.csr.ts + lo[i];
            // Weights w_x = exp(rate * x) up to a constant. A positive rate (weights growing with x)
            // is the mirror image of a negative one, so the CDF is always inverted with a negative
            // rate: expm1 of a negative argument never overflows (W5). The gap is taken from exact
            // integer distances.
            const uint64_t d0 = timeDistance(ts[0], in.tau[i]), d1 = timeDistance(ts[1], in.tau[i]);
            const double rate = -s.lambda * (d1 >= d0 ? static_cast<double>(d1 - d0) : -static_cast<double>(d0 - d1));
            const bool mirrored = rate > 0;
            const double r = mirrored ? -rate : rate;
            const double total = expm1(r * static_cast<double>(n));
            for (int64_t d = 0; d < c; ++d) {
                const double u = uniform01(drawKey(s, in, i, d));
                int64_t x = 0;
                if (fabs(r) < 1e-12) {
                    x = static_cast<int64_t>(u * static_cast<double>(n));
                } else {
                    x = static_cast<int64_t>(floor(log1p(u * total) / r));
                }
                x = x < 0 ? 0 : x >= n ? n - 1 : x;
                chosen[d] = mirrored ? n - 1 - x : x;
            }
        } else {
            const int64_t* ts = s.step.csr.ts + lo[i];
            const int64_t tau = in.tau[i];
            // Weights relative to the nearest candidate: exp(-lambda * (|t - tau| - dmin)) is 1 for
            // it, so the total never underflows to 0 (W5: with TIMESTAMP micros and a per-second
            // lambda, or tau = -infinity, every absolute weight is 0 and the draw fell on the last
            // candidate). Distances are exact integers: at 2^63 a double cannot tell them apart.
            uint64_t dmin = timeDistance(ts[0], tau);
            for (int64_t x = 1; x < n; ++x) {
                const uint64_t dx = timeDistance(ts[x], tau);
                dmin = dx < dmin ? dx : dmin;
            }
            const auto weight = [&](int64_t x) {
                return exp(-s.lambda * static_cast<double>(timeDistance(ts[x], tau) - dmin));
            };
            double total = 0;
            for (int64_t x = 0; x < n; ++x) {
                total += weight(x);
            }
            for (int64_t d = 0; d < c; ++d) {
                const double u = uniform01(drawKey(s, in, i, d)) * total;
                double prefix = 0;
                int64_t x = 0;
                for (; x < n; ++x) {
                    prefix += weight(x);
                    if (prefix > u) {
                        break;
                    }
                }
                chosen[d] = x < n ? x : n - 1;
            }
        }
        for (int64_t d = 0; d < c; ++d) {
            writeChild(in, i, s.step.csr, lo[i] + chosen[d], out, off[i] + d);
        }
    }
}

} // namespace

Frontier sampleOp(const Frontier& in, const SampleOp& op, const OpContext& ctx) {
    DevSample s;
    s.step = resolve(op.step, ctx);
    s.policy = op.policy;
    s.k = op.k;
    if (op.policy == Policy::UNIFORM || op.policy == Policy::UNIFORM_NR || op.policy == Policy::EXP) {
        s.rngSeed = resolve(op.rngSeed, *ctx.seeds);
    }
    s.lambda = op.lambda;
    auto fanouts = detail::toDevice(op.fanouts.data(), op.fanouts.size());
    s.fanouts = op.fanouts.empty() ? nullptr : fanouts.data();
    s.numFanouts = static_cast<int32_t>(op.fanouts.size());
    auto uniform = deviceVector<uint8_t>(op.closedForm ? s.step.csr.numVertices : 0);
    if (op.closedForm) {
        const TcsrView c = s.step.csr;
        uint8_t* up = uniform.data();
        thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), c.numVertices, [=] __device__(int64_t v) {
            const int64_t a = c.rowPtr[v], b = c.rowPtr[v + 1];
            bool same = true;
            for (int64_t e = a + 2; same && e < b; ++e) {
                same = c.ts[e] - c.ts[e - 1] == c.ts[a + 1] - c.ts[a];
            }
            up[v] = same;
        });
        s.uniform = up;
    }
    const int64_t n = in.size();
    auto lo = deviceVector<int64_t>(n);
    auto nc = deviceVector<int64_t>(n);
    auto cnt = deviceVector<int64_t>(n);
    auto off = deviceVector<int64_t>(n + 1);
    auto tooMany = deviceVector<int32_t>(1);
    GG_CUDA_CHECK(cudaMemsetAsync(tooMany.data(), 0, sizeof(int32_t), rawStream()));
    if (n > 0) {
        sampleCountKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(s, in.view(), lo.data(),
            nc.data(), cnt.data(), tooMany.data());
        checkLaunch();
    }
    const int64_t total = detail::exclusiveScan(cnt.data(), off.data(), n);
    if (detail::readValue(tooMany.data())) {
        throw RuntimeException("sample: a vertex has 2^32 or more candidate edges (EC-11)");
    }
    Frontier out(total, in.layout());
    if (total == 0) {
        return out;
    }
    if (op.policy == Policy::UNIFORM_NR || op.policy == Policy::EXP) {
        auto scratch = deviceVector<int64_t>(total);
        sampleRowKernel<<<gridFor(n, 128), 128, 0, rawStream()>>>(s, in.view(), lo.data(),
            nc.data(), cnt.data(), off.data(), scratch.data(), out.view());
    } else {
        sampleFillKernel<<<gridFor(total), kBlock, 0, rawStream()>>>(s, in.view(), lo.data(),
            nc.data(), cnt.data(), off.data(), out.view());
    }
    checkLaunch();
    gpu::stream().sync(); // fanouts / scratch are freed on return
    return out;
}

// ---- select (TM-06) ------------------------------------------------------------------------

namespace {

__global__ void selectFlagsKernel(DevSelect sel, FrontierView in, uint8_t* keep) {
    GG_TEMPORAL_GRID_STRIDE(i, in.n) {
        bool k = true;
        for (int c = 0; c < sel.n; ++c) {
            k = k && compareValues(evalOperand(sel.lhs[c], in, i), sel.op[c],
                         evalOperand(sel.rhs[c], in, i));
        }
        keep[i] = k;
    }
}

} // namespace

rmm::device_uvector<int64_t> detail::keptPositions(const rmm::device_uvector<uint8_t>& keep) {
    const int64_t n = static_cast<int64_t>(keep.size());
    auto perm = deviceVector<int64_t>(n);
    const uint8_t* k = keep.data();
    auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), perm.begin(),
        [k] __device__(int64_t i) { return k[i] != 0; });
    perm.resize(end - perm.begin(), gpu::stream());
    detail::charge(n, static_cast<int64_t>(perm.size()) * 8);
    return perm;
}

Frontier selectOp(const Frontier& in, const SelectOp& op, const OpContext& ctx) {
    if (op.all.empty() || in.empty()) {
        return in.copy();
    }
    if (op.all.size() > MAX_CMPS) {
        throw NotImplementedException("select with more than 8 comparisons");
    }
    DevSelect sel;
    sel.n = static_cast<int>(op.all.size());
    for (int c = 0; c < sel.n; ++c) {
        sel.lhs[c] = resolve(op.all[c].lhs, *ctx.seeds);
        sel.rhs[c] = resolve(op.all[c].rhs, *ctx.seeds);
        sel.op[c] = op.all[c].op;
    }
    auto keep = deviceVector<uint8_t>(in.size());
    detail::charge(in.size() * 8 * sel.n, in.size());
    selectFlagsKernel<<<gridFor(in.size()), kBlock, 0, rawStream()>>>(sel, in.view(), keep.data());
    checkLaunch();
    return in.gather(detail::keptPositions(keep));
}

// ---- merge (TM-07) -------------------------------------------------------------------------

namespace {

__global__ void headsKernel(const uint64_t* key, const int64_t* tau, const int64_t* perm,
    int64_t n, uint8_t* head) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        bool h = i == 0;
        if (!h) {
            const int64_t a = perm[i], b = perm[i - 1];
            h = key[a] != key[b] || (tau && tau[a] != tau[b]);
        }
        head[i] = h;
    }
}

} // namespace

namespace detail {
KeyPacking packingFor(const OpContext& ctx) {
    return KeyPacking{detail::bitsFor(std::max<int64_t>(ctx.seeds->numQueries, 1)),
        detail::bitsFor(std::max<int64_t>(ctx.graph->numVertices(), 1))};
}

// (q, v) packed into one unsigned key: q in the high bits. v is 0 when the key has no v.
__global__ void packKeysKernel(const int32_t* q, const int32_t* v, int vBits, int64_t n,
    uint64_t* out) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        out[i] = (static_cast<uint64_t>(static_cast<uint32_t>(q[i])) << vBits) |
                 (v ? static_cast<uint64_t>(static_cast<uint32_t>(v[i])) : 0);
    }
}

rmm::device_uvector<uint64_t> packKeys(const Frontier& f, uint8_t keys, const KeyPacking& p) {
    auto out = deviceVector<uint64_t>(f.size());
    if (f.size()) {
        charge(f.size() * 8, f.size() * 8);
        packKeysKernel<<<gridFor(f.size()), kBlock, 0, rawStream()>>>(f.q.data(),
            (keys & KEY_V) ? f.v.data() : nullptr, (keys & KEY_V) ? p.vBits : 0, f.size(),
            out.data());
        checkLaunch();
    }
    return out;
}

} // namespace detail

namespace {

struct SaturatingAdd {
    __device__ int64_t operator()(int64_t x, int64_t y) const {
        return x > INT64_MAX - y ? INT64_MAX : x + y;
    }
};

} // namespace

namespace {
Frontier mergeWithReps(const Frontier& in, const MergeSpec& spec, const OpContext& ctx,
    rmm::device_uvector<int64_t>* repsOut);
} // namespace

Frontier mergeOp(const Frontier& in, const MergeSpec& spec, const OpContext& ctx) {
    return mergeWithReps(in, spec, ctx, nullptr);
}

namespace {

// merge, also returning the input position of each output row (its group's representative).
Frontier mergeWithReps(const Frontier& in, const MergeSpec& spec, const OpContext& ctx,
    rmm::device_uvector<int64_t>* repsOut) {
    const int64_t n = in.size();
    if (n == 0) {
        if (repsOut) {
            *repsOut = deviceVector<int64_t>(0);
        }
        return in.copy();
    }
    const detail::KeyPacking pk = detail::packingFor(ctx);
    auto key = detail::packKeys(in, spec.keys, pk);
    auto perm = deviceVector<int64_t>(n);
    thrust::sequence(policy(), perm.begin(), perm.end());
    // Least significant first: e, hop, the agg's time order, the key's tau, then (q, v).
    detail::stableSortPass<int64_t>(in.e.data(), perm);
    detail::stableSortPass<uint32_t>(reinterpret_cast<const uint32_t*>(in.hop.data()), perm);
    const bool keyTau = spec.keys & KEY_TAU;
    if (spec.agg == Agg::MIN_T || keyTau) {
        detail::stableSortPass<int64_t>(in.tau.data(), perm);
    } else if (spec.agg == Agg::MAX_T) {
        auto notTau = deviceVector<int64_t>(n);
        thrust::transform(policy(), in.tau.begin(), in.tau.end(), notTau.begin(),
            [] __device__(int64_t t) { return ~t; });
        detail::stableSortPass<int64_t>(notTau.data(), perm);
    }
    const int keyBits = pk.qBits + ((spec.keys & KEY_V) ? pk.vBits : 0);
    detail::stableSortPass<uint64_t>(key.data(), perm, 0, std::min(keyBits, 64));

    auto head = deviceVector<uint8_t>(n);
    detail::charge(n * 32, n + n * 8); // two rows' keys through perm; the flag; the sequence of perm
    headsKernel<<<gridFor(n), kBlock, 0, rawStream()>>>(key.data(),
        keyTau ? in.tau.data() : nullptr, perm.data(), n, head.data());
    checkLaunch();
    auto headPos = detail::keptPositions(head); // positions in sorted order
    const int64_t groups = static_cast<int64_t>(headPos.size());
    auto reps = deviceVector<int64_t>(groups);
    detail::charge(groups * 16, groups * 8);
    const int64_t* pp = perm.data();
    thrust::transform(policy(), headPos.begin(), headPos.end(), reps.begin(),
        [pp] __device__(int64_t p) { return pp[p]; });
    Frontier out = in.gather(reps);
    if (repsOut) {
        *repsOut = std::move(reps);
    }
    if (spec.agg == Agg::COUNT || (spec.agg == Agg::SUM_A && in.layout().annotation)) {
        // Group sizes / sums over the sorted order.
        auto groupId = deviceVector<int64_t>(n);
        const uint8_t* hp = head.data();
        auto heads64 = thrust::make_transform_iterator(thrust::make_counting_iterator<int64_t>(0),
            [hp] __device__(int64_t i) -> int64_t { return hp[i]; });
        thrust::inclusive_scan(policy(), heads64, heads64 + n, groupId.begin());
        auto vals = deviceVector<int64_t>(n);
        if (spec.agg == Agg::COUNT) {
            thrust::fill(policy(), vals.begin(), vals.end(), int64_t{1});
        } else {
            vals = detail::gather(in.a.data(), perm);
        }
        auto outKeys = deviceVector<int64_t>(groups);
        auto sums = deviceVector<int64_t>(groups);
        thrust::reduce_by_key(policy(), groupId.begin(), groupId.end(), vals.begin(),
            outKeys.begin(), sums.begin(), thrust::equal_to<int64_t>(), SaturatingAdd{});
        if (!out.layout().annotation) {
            throw InternalException("COUNT merge needs the annotation column");
        }
        out.a = std::move(sums);
        if (ctx.saturated && spec.agg == Agg::SUM_A) {
            const bool sat = thrust::any_of(policy(), out.a.begin(), out.a.end(),
                [] __device__(int64_t x) { return x == INT64_MAX; });
            *ctx.saturated = *ctx.saturated || sat;
        }
    }
    return out;
}

} // namespace

Frontier bindOp(Frontier in, const BindOp& op) {
    const int s = static_cast<int>(op.slot) - static_cast<int>(Col::SLOT0);
    if (s < 0 || s >= NUM_SLOTS || !((in.layout().slots >> s) & 1)) {
        throw InternalException("bind into a slot the layout lacks");
    }
    const FrontierView f = in.view();
    const uint8_t col = static_cast<uint8_t>(op.src);
    int64_t* dst = in.slot[s].data();
    thrust::for_each_n(policy(), thrust::make_counting_iterator<int64_t>(0), in.size(),
        [f, col, dst] __device__(int64_t i) { dst[i] = rowValue(f, col, i); });
    return in;
}

// ---- Plans (TM-09, TM-10, TM-12) -----------------------------------------------------------

FrontierLayout layoutFor(const Plan& plan) {
    FrontierLayout l;
    l.annotation = plan.semiring == Semiring::COUNT;
    std::function<void(const Pipeline&)> walk = [&](const Pipeline& ops) {
        for (auto& op : ops) {
            if (auto* e = std::get_if<ExpandOp>(&op.node)) {
                l.parent = l.parent || e->keepParent;
            } else if (auto* s = std::get_if<SampleOp>(&op.node)) {
                l.parent = l.parent || s->keepParent;
            } else if (auto* b = std::get_if<BindOp>(&op.node)) {
                l.slots |= static_cast<uint8_t>(1u << (static_cast<int>(b->slot) -
                                                       static_cast<int>(Col::SLOT0)));
            } else if (auto* f = std::get_if<FixOp>(&op.node)) {
                walk(f->body);
            } else if (auto* y = std::get_if<LayeredOp>(&op.node)) {
                walk(y->body);
            }
        }
    };
    walk(plan.ops);
    // COUNT merges write a.
    std::function<void(const Pipeline&)> counts = [&](const Pipeline& ops) {
        for (auto& op : ops) {
            if (auto* m = std::get_if<MergeOp>(&op.node); m && m->spec.agg == Agg::COUNT) {
                l.annotation = true;
            } else if (auto* f = std::get_if<FixOp>(&op.node)) {
                l.annotation = l.annotation || f->merge.agg == Agg::COUNT;
                counts(f->body);
            } else if (auto* y = std::get_if<LayeredOp>(&op.node)) {
                l.annotation = l.annotation || (y->merge && y->merge->agg == Agg::COUNT);
                counts(y->body);
            }
        }
    };
    counts(plan.ops);
    return l;
}

namespace {

// Rows of n not dominated by a (both merge outputs on the same keys, so sorted by key).
__global__ void dominatedKernel(const uint64_t* nKey, const int64_t* nTau, int64_t nn,
    const uint64_t* aKey, const int64_t* aTau, int64_t na, bool keyTau, int mode, uint8_t* keep) {
    GG_TEMPORAL_GRID_STRIDE(i, nn) {
        // lower_bound of (nKey[i], nTau[i]) in a.
        int64_t lo = 0, hi = na;
        while (lo < hi) {
            const int64_t m = lo + (hi - lo) / 2;
            const bool less = aKey[m] < nKey[i] || (keyTau && aKey[m] == nKey[i] && aTau[m] < nTau[i]);
            if (less) {
                lo = m + 1;
            } else {
                hi = m;
            }
        }
        bool dominated = false;
        if (lo < na && aKey[lo] == nKey[i] && (!keyTau || aTau[lo] == nTau[i])) {
            dominated = mode == 1 ? aTau[lo] <= nTau[i] : mode == 2 ? aTau[lo] >= nTau[i] : true;
        }
        keep[i] = !dominated;
    }
}

// Representatives taken from the second part of a concatenation (rows at or after `first`).
struct FromSecond {
    int64_t first;
    __device__ uint8_t operator()(int64_t r) const { return r >= first; }
};

__global__ void markActiveKernel(const int32_t* q, int64_t n, int32_t iteration, int32_t* lastActive) {
    GG_TEMPORAL_GRID_STRIDE(i, n) {
        lastActive[q[i]] = iteration;
    }
}

class Executor {
public:
    Executor(const OpContext& ctx, const ExecOptions& options, ExecStats& stats,
        FrontierLayout layout)
        : ctx{ctx}, options{options}, stats{stats}, layout{layout},
          lastActive(deviceVector<int32_t>(ctx.seeds->numQueries)) {
        thrust::fill(policy(), lastActive.begin(), lastActive.end(), 0);
    }

    // Runs ops on f. When trailing is given and the pipeline ends in an expand, the merge is
    // applied here (chunked if TM-12 asks for it) and *merged is set.
    Frontier pipeline(const Pipeline& ops, Frontier f, const MergeSpec* trailing = nullptr,
        bool* merged = nullptr) {
        for (size_t i = 0; i < ops.size(); ++i) {
            auto* ex = std::get_if<ExpandOp>(&ops[i].node);
            const MergeSpec* next = nullptr;
            if (ex && i + 1 < ops.size()) {
                if (auto* m = std::get_if<MergeOp>(&ops[i + 1].node)) {
                    next = &m->spec;
                }
            } else if (ex && i + 1 == ops.size()) {
                next = trailing;
            }
            if (ex && next && options.maxExpandRows > 0) {
                f = expandMerge(f, *ex, *next);
                if (i + 1 < ops.size()) {
                    ++i; // the merge is done
                } else if (merged) {
                    *merged = true;
                }
                continue;
            }
            f = apply(ops[i], std::move(f));
        }
        return f;
    }

    std::vector<int32_t> hostLastActive() {
        std::vector<int32_t> h(lastActive.size());
        if (!h.empty()) {
            GG_CUDA_CHECK(cudaMemcpyAsync(h.data(), lastActive.data(), h.size() * 4,
                cudaMemcpyDeviceToHost, rawStream()));
        }
        gpu::stream().sync();
        return h;
    }

private:
    Frontier apply(const Op& op, Frontier f) {
        if (auto* e = std::get_if<ExpandOp>(&op.node)) {
            Frontier out = expandOp(f, *e, ctx);
            stats.expandedRows += out.size();
            return out;
        }
        if (auto* s = std::get_if<SampleOp>(&op.node)) {
            return sampleOp(f, *s, ctx);
        }
        if (auto* sel = std::get_if<SelectOp>(&op.node)) {
            return selectOp(f, *sel, ctx);
        }
        if (auto* m = std::get_if<MergeOp>(&op.node)) {
            return mergeOp(f, m->spec, ctx);
        }
        if (auto* b = std::get_if<BindOp>(&op.node)) {
            return bindOp(std::move(f), *b);
        }
        if (auto* fx = std::get_if<FixOp>(&op.node)) {
            return fix(*fx, std::move(f));
        }
        return layered(std::get<LayeredOp>(op.node), std::move(f));
    }

    // TM-12: expand followed by merge, in chunks of input rows whose output fits the budget.
    Frontier expandMerge(const Frontier& in, const ExpandOp& ex, const MergeSpec& m) {
        const DevStep s = resolve(ex.step, ctx);
        auto r = computeRanges(in, s, ctx);
        if (r.total <= options.maxExpandRows) {
            stats.expandedRows += r.total;
            return mergeOp(expandOp(in, ex, ctx), m, ctx);
        }
        std::vector<int64_t> off(in.size() + 1);
        GG_CUDA_CHECK(cudaMemcpyAsync(off.data(), r.off.data(), off.size() * 8,
            cudaMemcpyDeviceToHost, rawStream()));
        gpu::stream().sync();
        // COUNT counts rows per chunk, then the chunk counts are summed.
        const MergeSpec chunkSpec = m;
        const MergeSpec finalSpec = m.agg == Agg::COUNT ? MergeSpec{m.keys, Agg::SUM_A} : m;
        std::vector<Frontier> parts;
        int64_t begin = 0;
        while (begin < in.size()) {
            int64_t end = begin + 1;
            while (end < in.size() && off[end + 1] - off[begin] <= options.maxExpandRows) {
                ++end;
            }
            Frontier expanded = expandOp(in.slice(begin, end), ex, ctx);
            stats.expandedRows += expanded.size();
            parts.push_back(mergeOp(expanded, chunkSpec, ctx));
            ++stats.expandChunks;
            begin = end;
        }
        std::vector<const Frontier*> ptrs;
        for (auto& p : parts) {
            ptrs.push_back(&p);
        }
        return mergeOp(Frontier::concat(ptrs, layout), finalSpec, ctx);
    }

    void markActive(const Frontier& f, int32_t iteration) {
        if (f.size()) {
            detail::charge(f.size() * 4, f.size() * 4);
            markActiveKernel<<<gridFor(f.size()), kBlock, 0, rawStream()>>>(f.q.data(), f.size(),
                iteration, lastActive.data());
            checkLaunch();
        }
    }

    Frontier notDominated(const Frontier& n, const Frontier& a, const MergeSpec& m) {
        if (n.empty() || a.empty()) {
            return n.copy();
        }
        const detail::KeyPacking pk = detail::packingFor(ctx);
        auto nKey = detail::packKeys(n, m.keys, pk);
        auto aKey = detail::packKeys(a, m.keys, pk);
        const bool keyTau = m.keys & KEY_TAU;
        const int mode = keyTau ? 0 : m.agg == Agg::MIN_T ? 1 : m.agg == Agg::MAX_T ? 2 : 0;
        auto keep = deviceVector<uint8_t>(n.size());
        dominatedKernel<<<gridFor(n.size()), kBlock, 0, rawStream()>>>(nKey.data(),
            n.tau.data(), n.size(), aKey.data(), a.tau.data(), a.size(), keyTau, mode,
            keep.data());
        checkLaunch();
        return n.gather(detail::keptPositions(keep));
    }

    Frontier fix(const FixOp& op, Frontier f0) {
        const int32_t maxIter =
            op.maxIter > 0 ? op.maxIter :
            (op.merge.keys & KEY_TAU) ?
                             static_cast<int32_t>(std::min<int64_t>(ctx.graph->numEdges() + 1, INT32_MAX)) :
                             std::max(ctx.graph->numVertices(), 1);
        Frontier a = mergeOp(f0, op.merge, ctx);
        Frontier delta = a.copy();
        thrust::fill(policy(), lastActive.begin(), lastActive.end(), 0);
        stats.terminated = true;
        int32_t i = 1;
        // Selecting aggregates: one merge of A u N per round. A's rows come first and have fewer
        // hops, so they win every tie; the new delta is exactly the representatives taken from N
        // (= merge(N) not dominated by A). Fewer sorts and host synchronizations per round.
        const bool fused = options.maxExpandRows == 0 &&
                           (op.merge.agg == Agg::MIN_T || op.merge.agg == Agg::MAX_T || op.merge.agg == Agg::ANY);
        for (; i <= maxIter; ++i) {
            processor::checkStatement(); // G-5
            if (fused) {
                Frontier n = pipeline(op.body, std::move(delta));
                const int64_t na = a.size();
                auto reps = deviceVector<int64_t>(0);
                Frontier merged = mergeWithReps(Frontier::concat({&a, &n}, layout), op.merge, ctx, &reps);
                detail::charge(static_cast<int64_t>(reps.size()) * 8, static_cast<int64_t>(reps.size()));
                auto fresh = deviceVector<uint8_t>(reps.size());
                thrust::transform(policy(), reps.begin(), reps.end(), fresh.begin(), FromSecond{na});
                delta = merged.gather(detail::keptPositions(fresh));
                if (delta.empty()) {
                    break;
                }
                markActive(delta, i);
                a = std::move(merged);
                continue;
            }
            bool merged = false;
            Frontier n = pipeline(op.body, std::move(delta), &op.merge, &merged);
            if (!merged) {
                n = mergeOp(n, op.merge, ctx);
            }
            delta = notDominated(n, a, op.merge);
            if (delta.empty()) {
                break;
            }
            markActive(delta, i);
            a = mergeOp(Frontier::concat({&a, &delta}, layout), op.merge, ctx);
        }
        if (i > maxIter) {
            stats.terminated = false;
            i = maxIter;
        }
        stats.iterations = i;
        return a;
    }

    Frontier layered(const LayeredOp& op, Frontier f) {
        const int32_t maxIter = op.maxIter > 0 ? op.maxIter : 4 * ctx.graph->numVertices() + 64;
        std::vector<Frontier> layers;
        layers.push_back(f.copy());
        thrust::fill(policy(), lastActive.begin(), lastActive.end(), 0);
        stats.terminated = true;
        int32_t i = 1;
        for (;; ++i) {
            if (op.k) {
                SelectOp live{{cmp(*op.k, CmpOp::GE, Operand::constant(i))}};
                f = selectOp(f, live, ctx);
            }
            if (f.empty()) {
                break;
            }
            if (i > maxIter) {
                stats.terminated = false;
                break;
            }
            bool merged = false;
            f = pipeline(op.body, std::move(f), op.merge ? &*op.merge : nullptr, &merged);
            if (op.merge && !merged) {
                f = mergeOp(f, *op.merge, ctx);
            }
            markActive(f, i);
            layers.push_back(f.copy());
        }
        stats.iterations = i - 1;
        std::vector<const Frontier*> ptrs;
        for (auto& l : layers) {
            ptrs.push_back(&l);
        }
        return Frontier::concat(ptrs, layout);
    }

    const OpContext& ctx;
    const ExecOptions& options;
    ExecStats& stats;
    FrontierLayout layout;
    rmm::device_uvector<int32_t> lastActive;
};

} // namespace

Frontier execute(const Plan& plan, const TemporalGraph& graph, const DeviceSeeds& seeds,
    const ExecOptions& options, ExecStats* stats) {
    if (options.check) {
        requireLegal(plan, seeds.schema());
    }
    ExecStats local;
    ExecStats& s = stats ? *stats : local;
    s = ExecStats{};
    bool saturated = false;
    OpContext ctx{&graph, &seeds, options.groupByVertex, &saturated};
    int64_t searches = 0;
    ctx.shareRanges = options.shareTimeSeries;
    ctx.segmentSearches = &searches;
    const FrontierLayout layout = layoutFor(plan);
    Executor ex(ctx, options, s, layout);
    Frontier out = ex.pipeline(plan.ops, seedFrontier(seeds, layout));
    s.lastActive = ex.hostLastActive();
    s.saturated = saturated;
    s.segmentSearches = searches;
    gpu::stream().sync();
    return out;
}

} // namespace creekdb::temporal
