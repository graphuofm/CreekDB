#include "graph/recursive.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <limits>
#include <string>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

#include "creekdb/exception.h"
#include "graph/detail/device_utils.cuh"
#include "graph/detail/load_balance.cuh"
#include "graph/detail/pair_table.cuh"
#include "graph/expand.h"

namespace creekdb::graph {

using namespace detail;

namespace {

constexpr int64_t kNone = std::numeric_limits<int64_t>::max();
constexpr int64_t kCountMax = std::numeric_limits<int64_t>::max();

// ------------------------------------------------------------------ column helpers

template <typename T>
std::unique_ptr<cudf::column> makeColumn(rmm::device_uvector<T>&& v, cudf::type_id id) {
    auto size = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{id}, size, v.release(),
        rmm::device_buffer{}, 0);
}

std::unique_ptr<cudf::column> makeList(rmm::device_uvector<int32_t>&& offsets,
    std::unique_ptr<cudf::column> child) {
    auto rows = static_cast<cudf::size_type>(offsets.size() - 1);
    auto offsetColumn = makeColumn(std::move(offsets), cudf::type_id::INT32);
    return cudf::make_lists_column(rows, std::move(offsetColumn), std::move(child), 0,
        rmm::device_buffer{});
}

template <typename T>
void growTo(rmm::device_uvector<T>& v, int64_t n) {
    if (static_cast<int64_t>(v.capacity()) < n) {
        v.reserve(std::max<int64_t>(n, 2 * static_cast<int64_t>(v.capacity())), stream());
    }
    v.resize(n, stream());
}

template <typename Pred>
rmm::device_uvector<int64_t> selectIndices(int64_t n, Pred pred) {
    auto out = deviceVector<int64_t>(n);
    auto counting = thrust::make_counting_iterator<int64_t>(0);
    auto end = thrust::copy_if(policy(), counting, counting + n, out.begin(), pred);
    out.resize(end - out.begin(), stream());
    return out;
}

__device__ __forceinline__ void atomicAddSaturating(int64_t* address, int64_t value) {
    auto* p = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *p, assumed;
    do {
        assumed = old;
        int64_t a = static_cast<int64_t>(assumed);
        int64_t sum = a > kCountMax - value ? kCountMax : a + value;
        old = atomicCAS(p, assumed, static_cast<unsigned long long>(sum));
    } while (old != assumed);
}

__host__ __device__ __forceinline__ int64_t costBits(double c) {
    int64_t bits;
    memcpy(&bits, &c, sizeof bits);
    return bits;
}

// ------------------------------------------------------------------ records

// Device view of the record arrays: one record per discovered (source, vertex[, level]) or per
// partial path, with a parent record for path reconstruction.
struct RecordsView {
    int64_t* source;
    int64_t* vertex;
    int64_t* parent;
    int64_t* edge;
    uint8_t* forward;
    int32_t* level;
    int64_t* count;
    double* cost;
    int64_t* previous; // weighted: the key's record before this one (or kNone)
};

struct Records {
    rmm::device_uvector<int64_t> source = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> vertex = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> parent = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> edge = deviceVector<int64_t>(0);
    rmm::device_uvector<uint8_t> forward = deviceVector<uint8_t>(0);
    rmm::device_uvector<int32_t> level = deviceVector<int32_t>(0);
    rmm::device_uvector<int64_t> count = deviceVector<int64_t>(0);
    rmm::device_uvector<double> cost = deviceVector<double>(0);
    rmm::device_uvector<int64_t> previous = deviceVector<int64_t>(0);
    bool withCount = false;
    bool withCost = false;
    bool withPath = true; // parent, edge, forward (only needed to rebuild or check paths)
    int64_t size = 0;

    void resize(int64_t n) {
        growTo(source, n);
        growTo(vertex, n);
        if (withPath) {
            growTo(parent, n);
            growTo(edge, n);
            growTo(forward, n);
        }
        growTo(level, n);
        if (withCount) growTo(count, n);
        if (withCost) growTo(cost, n);
        if (withCost) growTo(previous, n);
        size = n;
    }
    RecordsView view() {
        return {source.data(), vertex.data(), withPath ? parent.data() : nullptr,
            withPath ? edge.data() : nullptr, withPath ? forward.data() : nullptr, level.data(), withCount ? count.data() : nullptr, withCost ? cost.data() : nullptr,
            withCost ? previous.data() : nullptr};
    }
};

__global__ void initSourceRecords(RecordsView r, const int64_t* sourceVertex, int64_t n) {
    GG_GRID_STRIDE(u, n) {
        r.source[u] = u;
        r.vertex[u] = sourceVertex[u];
        if (r.parent) {
            r.parent[u] = -1;
            r.edge[u] = -1;
            r.forward[u] = 0;
        }
        r.level[u] = 0;
        if (r.count) r.count[u] = 1;
        if (r.cost) r.cost[u] = 0.0;
        if (r.previous) r.previous[u] = kNone;
    }
}

void initRecords(Records& records, const int64_t* sourceVertex, int64_t numSources) {
    records.resize(numSources);
    if (numSources > 0) {
        initSourceRecords<<<gridFor(numSources), kBlock, 0, stream().get()>>>(records.view(),
            sourceVertex, numSources);
        checkLaunch();
    }
}

// Key of a (unique source, vertex) pair.
struct KeyOf {
    int64_t numVertices;
    __device__ uint64_t operator()(int64_t source, int64_t vertex) const {
        return static_cast<uint64_t>(source) * static_cast<uint64_t>(numVertices) +
               static_cast<uint64_t>(vertex);
    }
};

// Per-row targets (recursiveExtend's `targets`): the (unique source, destination) pairs that some
// input row asks for, as sorted distinct keys over all unique sources (u * numVertices + vertex).
// Off: every destination is wanted.
struct WantedPairs {
    bool on = false;
    const uint64_t* keys = nullptr;
    int64_t size = 0;
    int64_t numVertices = 0;
    int64_t sourceBase = 0; // the first unique source of the group being computed
    __device__ int64_t position(uint64_t k) const {
        int64_t lo = 0, hi = size;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            if (keys[mid] < k) lo = mid + 1; else hi = mid;
        }
        return lo;
    }
    // source: the unique source's number within its group.
    __device__ bool test(int64_t source, int64_t vertex) const {
        if (!on) return true;
        uint64_t k = static_cast<uint64_t>(source + sourceBase) * static_cast<uint64_t>(numVertices) +
                     static_cast<uint64_t>(vertex);
        int64_t at = position(k);
        return at < size && keys[at] == k;
    }
};

// ------------------------------------------------------------------ frontier expansion

struct Candidates {
    ExpandResult result;
    int64_t size = 0;
    const int32_t* row = nullptr; // index within the frontier
    const int64_t* neighbor = nullptr;
    const int64_t* edge = nullptr;
    const uint8_t* forward = nullptr;
};

// Which frontier records may be extended.
struct ExpandRule {
    MaskView nodeMask;
    bool acyclicClosedStops = false; // ACYCLIC: a path back at its source stops
    const int64_t* sourceVertex = nullptr;
    // Weighted modes with per-row targets: per unique source, the cost from which a record can no
    // longer improve any wanted destination of its source (see runWeighted); such records rest.
    const double* costBound = nullptr;
    bool boundKeepsTies = false; // a record costing exactly the bound still extends (ALL WSHORTEST)
};

__global__ void frontierVertices(RecordsView r, int64_t begin, int64_t n, ExpandRule rule,
    int64_t* out) {
    GG_GRID_STRIDE(i, n) {
        int64_t q = begin + i;
        int64_t v = r.vertex[q];
        bool ok = true;
        if (r.level[q] > 0) {
            ok = rule.nodeMask.test(v);
            if (ok && rule.acyclicClosedStops && v == rule.sourceVertex[r.source[q]]) {
                ok = false;
            }
        }
        if (ok && rule.costBound) {
            double bound = rule.costBound[r.source[q]];
            ok = rule.boundKeepsTies ? r.cost[q] <= bound : r.cost[q] < bound;
        }
        out[i] = ok ? v : -1; // -1 is outside every CSR: no edges
    }
}

// Candidates per piece: bounded so that one level of a big batch does not need all of its
// candidate edges in memory at once.
int64_t pieceCandidates() {
    if (const char* forced = getenv("GG_RECURSIVE_PIECE")) { // tests: tiny pieces
        return std::max<int64_t>(1, atoll(forced));
    }
    uint64_t limit = gpu::isInitialized() && gpu::memoryLimit() > 0 ? gpu::memoryLimit()
                                                                     : (uint64_t{1} << 30);
    int64_t n = static_cast<int64_t>(limit / 96);
    n = std::max<int64_t>(n, int64_t{1} << 20);
    return std::min<int64_t>(n, std::numeric_limits<cudf::size_type>::max());
}

// RecursiveOptions::candidateEdges of the call running on this thread.
thread_local int64_t candidateEdgesSeen = 0;

// KERN-O17: makes the bytes of `ids` (n valid ids, any order, repeats allowed) known. A small set is
// handed to fill as it is: no wait to pick out the unknown ones, and ids known already are only
// computed again (frontier-sized work). From a quarter of the ids on, every id is computed once and
// the mask is complete.
void resolveLazy(const LazyMask& m, const int64_t* ids, int64_t n) {
    if (!m.active() || n <= 0 || m.complete) {
        return;
    }
    if (n * 4 >= m.size) {
        auto all = deviceVector<int64_t>(m.size);
        thrust::sequence(policy(), all.begin(), all.end(), int64_t{0});
        if (m.size > std::numeric_limits<cudf::size_type>::max()) {
            throw RuntimeException("recursive extend: a mask over more than 2^31 - 1 rows");
        }
        m.fill(cudf::column_view(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(m.size), all.data(),
            nullptr, 0));
        m.complete = true;
        return;
    }
    m.fill(cudf::column_view(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(n), ids, nullptr, 0));
}

// The candidates whose edge passes a (resolved) lazy edge mask.
ExpandResult keepPassing(ExpandResult r, const LazyMask& m) {
    auto keep = deviceVector<bool>(r.numRows());
    const int64_t* edges = r.edge->view().data<int64_t>();
    const uint8_t* values = m.values;
    const int64_t size = m.size;
    bool* k = keep.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(r.numRows()), [=] __device__(int64_t i) {
            int64_t e = edges[i];
            k[i] = e >= 0 && e < size && values[e] == 1;
        });
    cudf::column_view keepView(cudf::data_type{cudf::type_id::BOOL8}, static_cast<cudf::size_type>(r.numRows()),
        keep.data(), nullptr, 0);
    std::vector<cudf::column_view> cols{r.row->view(), r.neighbor->view(), r.edge->view()};
    if (r.forward) {
        cols.push_back(r.forward->view());
    }
    auto kept = cudf::apply_boolean_mask(cudf::table_view(cols), keepView, stream(), gpu::memoryResource())->release();
    ExpandResult out;
    out.row = std::move(kept[0]);
    out.neighbor = std::move(kept[1]);
    out.edge = std::move(kept[2]);
    if (r.forward) {
        out.forward = std::move(kept[3]);
    }
    return out;
}

// The incident edges of a frontier (records [begin, end)), produced in pieces; candidate rows
// are relative to begin.
class FrontierExpansion {
public:
    FrontierExpansion(const RecursiveGraph& g, Direction direction, Records& records,
        int64_t begin, int64_t end, const ExpandRule& rule, bool needEdges, bool needForward,
        MaskView neighborMask = {})
        : vertices_(deviceVector<int64_t>(end - begin)), lazyEdges_(g.lazyEdges.active() ? &g.lazyEdges : nullptr) {
        int64_t n = end - begin;
        if (g.lazyNodes.active() && n > 0 && begin > 0) {
            // The frontier's nodes are about to be tested. The first frontier (records from 0) is the
            // sources, which the node mask does not apply to.
            resolveLazy(g.lazyNodes, records.vertex.data() + begin, n);
        }
        if (n > 0) {
            frontierVertices<<<gridFor(n), kBlock, 0, stream().get()>>>(records.view(), begin,
                n, rule, vertices_.data());
            checkLaunch();
        }
        if (n > std::numeric_limits<cudf::size_type>::max()) {
            throw RuntimeException("recursive extend: frontier exceeds 2^31 - 1 paths");
        }
        cudf::column_view column(cudf::data_type{cudf::type_id::INT64},
            static_cast<cudf::size_type>(n), vertices_.data(), nullptr, 0);
        ExpandOptions options;
        options.direction = direction;
        // A lazy edge mask is applied after each piece, once its candidates' edges are known.
        options.edgeMask = lazyEdges_ ? MaskView{} : g.edgeMask;
        options.edgeMaskBackward = lazyEdges_ ? MaskView{} : g.edgeMaskBackward;
        options.neighborMask = neighborMask;
        options.emitForwardFlag = needForward;
        options.emitEdges = needEdges || lazyEdges_;
        expander_ = std::make_unique<Expander>(g.forward, g.backward, column, options);
        candidateEdgesSeen += expander_->numCandidates();
    }
    int64_t total() const { return expander_->numCandidates(); }
    bool done() const { return expander_->done(); }
    Candidates next(int64_t maxCandidates = pieceCandidates()) {
        Candidates c;
        c.result = expander_->next(maxCandidates);
        if (lazyEdges_ && c.result.numRows() > 0) {
            const int64_t* edges = c.result.edge->view().data<int64_t>();
            resolveLazy(*lazyEdges_, edges, c.result.numRows());
            c.result = keepPassing(std::move(c.result), *lazyEdges_);
        }
        c.size = c.result.numRows();
        c.row = c.result.row->view().data<int32_t>();
        c.neighbor = c.result.neighbor->view().data<int64_t>();
        c.edge = c.result.edge ? c.result.edge->view().data<int64_t>() : nullptr;
        c.forward = c.result.forward ? c.result.forward->view().data<uint8_t>() : nullptr;
        return c;
    }

private:
    rmm::device_uvector<int64_t> vertices_;
    const LazyMask* lazyEdges_ = nullptr;
    std::unique_ptr<Expander> expander_;
};

// ------------------------------------------------------------------ BFS (SHORTEST)

// The wanted pairs of the group's sources [sourceBase, sourceBase + numSources): positions in keys.
std::pair<int64_t, int64_t> wantedRange(const WantedPairs& wanted, int64_t numSources) {
    const uint64_t first = static_cast<uint64_t>(wanted.sourceBase) * static_cast<uint64_t>(wanted.numVertices);
    const uint64_t last = static_cast<uint64_t>(wanted.sourceBase + numSources) * static_cast<uint64_t>(wanted.numVertices);
    auto lo = thrust::lower_bound(policy(), wanted.keys, wanted.keys + wanted.size, first) - wanted.keys;
    auto hi = thrust::lower_bound(policy(), wanted.keys, wanted.keys + wanted.size, last) - wanted.keys;
    return {lo, hi};
}

// How many of the records [begin, end) are wanted pairs.
int64_t countWanted(Records& r, int64_t begin, int64_t end, const WantedPairs& wanted) {
    const int64_t* source = r.source.data();
    const int64_t* vertex = r.vertex.data();
    return thrust::count_if(policy(), thrust::make_counting_iterator<int64_t>(begin),
        thrust::make_counting_iterator<int64_t>(end),
        [=] __device__(int64_t q) -> bool { return wanted.test(source[q], vertex[q]); });
}

// Table field 0: record index of the key (claims of the current level: R + candidate).
__global__ void bfsInsertSources(PairTableView t, KeyOf key, const int64_t* sourceVertex,
    int64_t n) {
    GG_GRID_STRIDE(u, n) {
        int64_t s = t.insert(key(u, sourceVertex[u]));
        t.fields[0][s] = u;
    }
}

__global__ void bfsClaim(PairTableView t, KeyOf key, RecordsView r, int64_t frontierBegin,
    const int32_t* row, const int64_t* neighbor, int64_t n, int64_t base, int64_t* slots) {
    GG_GRID_STRIDE(c, n) {
        int64_t p = frontierBegin + row[c];
        int64_t s = t.insert(key(r.source[p], neighbor[c]));
        slots[c] = s;
        atomicMin(reinterpret_cast<long long*>(&t.fields[0][s]), static_cast<long long>(base + c));
    }
}

// New records for the winning candidates; the table then points at them.
__global__ void appendWinners(PairTableView t, RecordsView r, int64_t frontierBegin,
    const int64_t* winners, int64_t numWinners, const int32_t* row, const int64_t* neighbor,
    const int64_t* edge, const uint8_t* forward, const int64_t* slots, int64_t base,
    int32_t level, bool setTable) {
    GG_GRID_STRIDE(i, numWinners) {
        int64_t c = winners[i];
        int64_t p = frontierBegin + row[c];
        int64_t q = base + i;
        r.source[q] = r.source[p];
        r.vertex[q] = neighbor[c];
        if (r.parent) {
            r.parent[q] = p;
            r.edge[q] = edge[c];
            r.forward[q] = forward[c];
        }
        r.level[q] = level;
        if (r.count) r.count[q] = 0;
        if (setTable) t.fields[0][slots[c]] = q;
    }
}

struct BfsResult {
    Records records;
    PairTable table{{kNone}};
};

// With per-row targets the search stops after the level that reaches the last wanted pair: a pair's
// first record is its shortest path, and every record of that level is in place by then (ALL
// SHORTEST counts the paths of whole levels).
BfsResult runBfs(const RecursiveGraph& g, const RecursiveOptions& o, const int64_t* sourceVertex,
    int64_t numSources, int64_t numVertices, bool withPath, bool dense, const WantedPairs& wanted) {
    BfsResult b;
    b.records.withPath = withPath;
    initRecords(b.records, sourceVertex, numSources);
    int64_t missing = -1; // wanted pairs not reached yet; -1: no targets
    if (wanted.on) {
        auto [lo, hi] = wantedRange(wanted, numSources);
        missing = hi - lo - countWanted(b.records, 0, numSources, wanted);
    }
    KeyOf key{numVertices};
    if (dense) {
        b.table.makeDense(static_cast<uint64_t>(numSources) * static_cast<uint64_t>(numVertices));
    }
    b.table.reserve(numSources);
    if (numSources > 0) {
        bfsInsertSources<<<gridFor(numSources), kBlock, 0, stream().get()>>>(b.table.view(), key,
            sourceVertex, numSources);
        checkLaunch();
    }
    ExpandRule rule{g.nodeMask, false, sourceVertex};
    int64_t frontierBegin = 0, frontierEnd = numSources;
    for (int64_t level = 1; level <= o.upperBound && frontierEnd > frontierBegin && missing != 0; level++) {
        if (o.checkInterrupt) {
            o.checkInterrupt();
        }
        FrontierExpansion fe(g, o.direction, b.records, frontierBegin, frontierEnd, rule, withPath,
            withPath);
        int64_t levelBegin = b.records.size;
        while (!fe.done()) {
            auto c = fe.next();
            if (c.size == 0) continue;
            // Claims of this piece are base + i: keys claimed earlier (earlier levels or pieces)
            // hold smaller record numbers and keep them.
            int64_t base = b.records.size;
            b.table.reserve(base + c.size);
            auto slots = deviceVector<int64_t>(c.size);
            auto t = b.table.view();
            bfsClaim<<<gridFor(c.size), kBlock, 0, stream().get()>>>(t, key, b.records.view(),
                frontierBegin, c.row, c.neighbor, c.size, base, slots.data());
            checkLaunch();
            const int64_t* slotPtr = slots.data();
            int64_t* claims = t.fields[0];
            auto winners = selectIndices(c.size, [=] __device__(int64_t i) -> bool {
                return claims[slotPtr[i]] == base + i;
            });
            int64_t w = winners.size();
            b.records.resize(base + w);
            if (w > 0) {
                appendWinners<<<gridFor(w), kBlock, 0, stream().get()>>>(t, b.records.view(),
                    frontierBegin, winners.data(), w, c.row, c.neighbor, c.edge, c.forward,
                    slots.data(), base, static_cast<int32_t>(level), true);
                checkLaunch();
            }
        }
        frontierBegin = levelBegin;
        frontierEnd = b.records.size;
        if (wanted.on) {
            missing -= countWanted(b.records, frontierBegin, frontierEnd, wanted);
        }
    }
    return b;
}

// Dense variant for SHORTEST: visited (source, vertex) pairs in a bitmap of numSources *
// numVertices bits; the first candidate to set a bit wins (any shortest path is a valid answer).
__global__ void bfsDenseSources(uint32_t* bitmap, int64_t numVertices, const int64_t* sourceVertex,
    int64_t n) {
    GG_GRID_STRIDE(u, n) {
        uint64_t bit = static_cast<uint64_t>(u) * numVertices + sourceVertex[u];
        atomicOr(&bitmap[bit >> 5], 1u << (bit & 31));
    }
}

__global__ void bfsDenseClaim(uint32_t* bitmap, int64_t numVertices, RecordsView r,
    int64_t frontierBegin, const int32_t* row, const int64_t* neighbor, int64_t n, uint8_t* win) {
    GG_GRID_STRIDE(c, n) {
        int64_t p = frontierBegin + row[c];
        uint64_t bit = static_cast<uint64_t>(r.source[p]) * numVertices + neighbor[c];
        uint32_t mask = 1u << (bit & 31);
        uint32_t old = atomicOr(&bitmap[bit >> 5], mask);
        win[c] = (old & mask) == 0;
    }
}

Records runBfsDense(const RecursiveGraph& g, const RecursiveOptions& o,
    const int64_t* sourceVertex, int64_t numSources, int64_t numVertices, bool withPath,
    const WantedPairs& wanted) {
    Records records;
    records.withPath = withPath;
    initRecords(records, sourceVertex, numSources);
    int64_t missing = -1; // as in runBfs
    if (wanted.on) {
        auto [lo, hi] = wantedRange(wanted, numSources);
        missing = hi - lo - countWanted(records, 0, numSources, wanted);
    }
    uint64_t bits = static_cast<uint64_t>(numSources) * static_cast<uint64_t>(numVertices);
    auto bitmap = deviceVector<uint32_t>((bits + 31) / 32);
    GG_CUDA_CHECK(cudaMemsetAsync(bitmap.data(), 0, bitmap.size() * sizeof(uint32_t),
        stream().get()));
    if (numSources > 0) {
        bfsDenseSources<<<gridFor(numSources), kBlock, 0, stream().get()>>>(bitmap.data(),
            numVertices, sourceVertex, numSources);
        checkLaunch();
    }
    ExpandRule rule{g.nodeMask, false, sourceVertex};
    int64_t frontierBegin = 0, frontierEnd = numSources;
    PairTable unused({});
    for (int64_t level = 1; level <= o.upperBound && frontierEnd > frontierBegin && missing != 0; level++) {
        if (o.checkInterrupt) {
            o.checkInterrupt();
        }
        FrontierExpansion fe(g, o.direction, records, frontierBegin, frontierEnd, rule, withPath,
            withPath);
        int64_t levelBegin = records.size;
        while (!fe.done()) {
            auto c = fe.next();
            if (c.size == 0) continue;
            auto win = deviceVector<uint8_t>(c.size);
            bfsDenseClaim<<<gridFor(c.size), kBlock, 0, stream().get()>>>(bitmap.data(),
                numVertices, records.view(), frontierBegin, c.row, c.neighbor, c.size,
                win.data());
            checkLaunch();
            const uint8_t* wp = win.data();
            auto winners =
                selectIndices(c.size, [=] __device__(int64_t i) -> bool { return wp[i]; });
            int64_t w = winners.size();
            int64_t base = records.size;
            records.resize(base + w);
            if (w > 0) {
                appendWinners<<<gridFor(w), kBlock, 0, stream().get()>>>(unused.view(),
                    records.view(), frontierBegin, winners.data(), w, c.row, c.neighbor, c.edge,
                    c.forward, nullptr, base, static_cast<int32_t>(level), false);
                checkLaunch();
            }
        }
        frontierBegin = levelBegin;
        frontierEnd = records.size;
        if (wanted.on) {
            missing -= countWanted(records, frontierBegin, frontierEnd, wanted);
        }
    }
    return records;
}

// ------------------------------------------------------------------ explicit paths (TRAIL, ACYCLIC)

__global__ void checkPathCandidates(RecordsView r, int64_t frontierBegin, const int32_t* row,
    const int64_t* neighbor, const int64_t* edge, int64_t n, bool trail,
    const int64_t* sourceVertex, uint8_t* keep) {
    GG_GRID_STRIDE(c, n) {
        int64_t p = frontierBegin + row[c];
        bool ok = true;
        if (trail) {
            int64_t e = edge[c];
            for (int64_t q = p; r.level[q] > 0; q = r.parent[q]) {
                if (r.edge[q] == e) {
                    ok = false;
                    break;
                }
            }
        } else {
            int64_t v = neighbor[c];
            if (v != sourceVertex[r.source[p]]) {
                for (int64_t q = p; r.level[q] > 0; q = r.parent[q]) {
                    if (r.vertex[q] == v) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        keep[c] = ok ? 1 : 0;
    }
}

// How many of the records [begin, end) are result rows (selectOutput's test, for one level >= lowerBound).
int64_t countOutputRecords(Records& r, int64_t begin, int64_t end, const RecursiveOptions& o,
    const WantedPairs& wanted) {
    const int64_t* source = r.source.data();
    const int64_t* vertex = r.vertex.data();
    MaskView target = o.targetMask;
    return thrust::count_if(policy(), thrust::make_counting_iterator<int64_t>(begin),
        thrust::make_counting_iterator<int64_t>(end), [=] __device__(int64_t q) -> bool {
            return target.test(vertex[q]) && wanted.test(source[q], vertex[q]);
        });
}

[[noreturn]] void throwPathBudget(const char* what, int64_t budget) {
    throw PathBudgetExceeded("variable-length pattern: " + std::string(what) + " pass the limit of " +
                             std::to_string(budget) +
                             " (from the device memory limit). Add a LIMIT, lower the upper bound, "
                             "filter the pattern, or use SHORTEST.");
}

Records runExplicitPaths(const RecursiveGraph& g, const RecursiveOptions& o,
    const int64_t* sourceVertex, int64_t numSources, const WantedPairs& wanted) {
    Records records;
    initRecords(records, sourceVertex, numSources);
    bool trail = o.semantic == PathSemantic::TRAIL;
    ExpandRule rule{g.nodeMask, !trail, sourceVertex};
    int64_t frontierBegin = 0, frontierEnd = numSources;
    PairTable unused({});
    const int64_t budget = o.pathBudget == 0 ? pathBudget()
                           : o.pathBudget < 0 ? std::numeric_limits<int64_t>::max()
                                              : o.pathBudget;
    // KERN-E10: result paths found so far (pathLimit only). Records come out in their order, so
    // stopping after the piece that reaches the limit keeps the first rows of every source.
    int64_t found = 0;
    if (o.pathLimit >= 0 && o.lowerBound == 0) {
        found = countOutputRecords(records, 0, numSources, o, wanted);
    }
    bool stop = o.pathLimit >= 0 && found >= o.pathLimit;
    for (int64_t level = 1; level <= o.upperBound && frontierEnd > frontierBegin && !stop; level++) {
        if (o.checkInterrupt) {
            o.checkInterrupt();
        }
        FrontierExpansion fe(g, o.direction, records, frontierBegin, frontierEnd, rule, true,
            true, level == 1 ? o.firstHopMask : MaskView{});
        int64_t levelBegin = records.size;
        while (!fe.done()) {
            auto c = fe.next();
            if (c.size == 0) continue;
            auto keep = deviceVector<uint8_t>(c.size);
            checkPathCandidates<<<gridFor(c.size), kBlock, 0, stream().get()>>>(records.view(),
                frontierBegin, c.row, c.neighbor, c.edge, c.size, trail, sourceVertex,
                keep.data());
            checkLaunch();
            const uint8_t* k = keep.data();
            auto kept =
                selectIndices(c.size, [=] __device__(int64_t i) -> bool { return k[i] != 0; });
            int64_t w = kept.size();
            int64_t base = records.size;
            if (base + w > budget) {
                throwPathBudget("the partial paths of one search", budget);
            }
            records.resize(base + w);
            if (w > 0) {
                appendWinners<<<gridFor(w), kBlock, 0, stream().get()>>>(unused.view(),
                    records.view(), frontierBegin, kept.data(), w, c.row, c.neighbor, c.edge,
                    c.forward, nullptr, base, static_cast<int32_t>(level), false);
                checkLaunch();
            }
            if (o.pathLimit >= 0 && level >= o.lowerBound && w > 0) {
                found += countOutputRecords(records, base, base + w, o, wanted);
                if (found >= o.pathLimit) {
                    stop = true;
                    break;
                }
            }
        }
        frontierBegin = levelBegin;
        frontierEnd = records.size;
    }
    return records;
}

// ------------------------------------------------------------------ weighted (Bellman-Ford by hops)

// Table fields: 0 = current record of the key, 1 = best cost bits, 2 = winning candidate.
__global__ void wInsertSources(PairTableView t, KeyOf key, const int64_t* sourceVertex,
    int64_t n) {
    GG_GRID_STRIDE(u, n) {
        int64_t s = t.insert(key(u, sourceVertex[u]));
        t.fields[0][s] = u;
        t.fields[1][s] = costBits(0.0);
    }
}

__device__ __forceinline__ double candidateCost(RecordsView r, int64_t p, const double* weights,
    int64_t numEdgeIds, int64_t e) {
    double w = (e >= 0 && e < numEdgeIds) ? weights[e] : __longlong_as_double(0x7ff0000000000000ll);
    return r.cost[p] + w;
}

__global__ void wRelax(PairTableView t, KeyOf key, RecordsView r, int64_t frontierBegin,
    const int32_t* row, const int64_t* neighbor, const int64_t* edge, int64_t n,
    const double* weights, int64_t numEdgeIds, int64_t* slots) {
    GG_GRID_STRIDE(c, n) {
        int64_t p = frontierBegin + row[c];
        int64_t s = t.insert(key(r.source[p], neighbor[c]));
        slots[c] = s;
        double cost = candidateCost(r, p, weights, numEdgeIds, edge[c]);
        atomicMin(reinterpret_cast<long long*>(&t.fields[1][s]), costBits(cost));
    }
}

__global__ void wPickWinner(PairTableView t, RecordsView r, int64_t frontierBegin,
    const int32_t* row, const int64_t* edge, int64_t n, const double* weights,
    int64_t numEdgeIds, const int64_t* slots) {
    GG_GRID_STRIDE(c, n) {
        int64_t p = frontierBegin + row[c];
        int64_t s = slots[c];
        double cost = candidateCost(r, p, weights, numEdgeIds, edge[c]);
        if (isinf(cost) || costBits(cost) != t.fields[1][s]) {
            continue;
        }
        int64_t current = t.fields[0][s];
        if (current != kNone && !(cost < r.cost[current])) {
            continue;
        }
        atomicMin(reinterpret_cast<long long*>(&t.fields[2][s]), static_cast<long long>(c));
    }
}

__global__ void wAppend(PairTableView t, RecordsView r, int64_t frontierBegin,
    const int64_t* winners, int64_t numWinners, const int32_t* row, const int64_t* neighbor,
    const int64_t* edge, const uint8_t* forward, const int64_t* slots, int64_t base,
    int32_t level, const double* weights, int64_t numEdgeIds) {
    GG_GRID_STRIDE(i, numWinners) {
        int64_t c = winners[i];
        int64_t p = frontierBegin + row[c];
        int64_t q = base + i;
        r.source[q] = r.source[p];
        r.vertex[q] = neighbor[c];
        if (r.parent) {
            r.parent[q] = p;
            r.edge[q] = edge[c];
            r.forward[q] = forward[c];
        }
        r.level[q] = level;
        r.cost[q] = candidateCost(r, p, weights, numEdgeIds, edge[c]);
        int64_t s = slots[c];
        r.previous[q] = t.fields[0][s];
        t.fields[0][s] = q;
        t.fields[2][s] = kNone;
    }
}

struct WeightedResult {
    Records records;
    PairTable table{{kNone, costBits(std::numeric_limits<double>::infinity()), kNone}};
};

// WSHORTEST without paths needs only each key's current record: superseded ones are dropped
// now and then (records keep their order; the table is renumbered). Returns the new position of
// `firstNew` (the level's first record).
int64_t compactWeightedRecords(Records& records, PairTable& table, KeyOf key, int64_t firstNew) {
    int64_t n = records.size;
    auto t = table.view();
    auto rv = records.view();
    auto live = deviceVector<int64_t>(n);
    int64_t* lp = live.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t q) {
            int64_t s = t.find(key(rv.source[q], rv.vertex[q]));
            lp[q] = s >= 0 && t.fields[0][s] == q ? 1 : 0;
        });
    auto newIndex = deviceVector<int64_t>(n + 1);
    int64_t kept = exclusiveScanWithTotal(live.data(), newIndex.data(), n);
    if (kept == n) {
        return firstNew;
    }
    int64_t newFirst = readValue(newIndex.data() + firstNew);
    Records compacted;
    compacted.withCost = true;
    compacted.withPath = false;
    compacted.resize(kept);
    auto cv = compacted.view();
    const int64_t* ni = newIndex.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t q) {
            if (!lp[q]) return;
            int64_t j = ni[q];
            cv.source[j] = rv.source[q];
            cv.vertex[j] = rv.vertex[q];
            cv.level[j] = rv.level[q];
            cv.cost[j] = rv.cost[q];
            cv.previous[j] = kNone;
            t.fields[0][t.find(key(rv.source[q], rv.vertex[q]))] = j;
        });
    records = std::move(compacted);
    return newFirst;
}

__global__ void wFindSlots(PairTableView t, KeyOf key, RecordsView r, int64_t frontierBegin,
    const int32_t* row, const int64_t* neighbor, int64_t n, int64_t* slots) {
    GG_GRID_STRIDE(c, n) {
        slots[c] = t.find(key(r.source[frontierBegin + row[c]], neighbor[c]));
    }
}

// The largest current cost among the wanted destinations of every unique source of the group
// (+infinity while one is unreached, below zero for a source nobody asks about).
void wantedCostBounds(const WantedPairs& wanted, std::pair<int64_t, int64_t> range, PairTableView t,
    RecordsView r, double* bound, int64_t numSources) {
    thrust::fill_n(policy(), bound, numSources, -1.0);
    const uint64_t* keys = wanted.keys;
    const uint64_t numVertices = static_cast<uint64_t>(wanted.numVertices);
    const uint64_t base = static_cast<uint64_t>(wanted.sourceBase);
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(range.first),
        thrust::make_counting_iterator<int64_t>(range.second), [=] __device__(int64_t i) {
            const uint64_t u = keys[i] / numVertices - base;
            int64_t s = t.find(keys[i] - base * numVertices);
            int64_t q = s >= 0 ? t.fields[0][s] : kNone;
            double cost = q == kNone ? __longlong_as_double(0x7ff0000000000000ll) : r.cost[q];
            // Costs are not negative: their bits order like the numbers, and -1.0 is below all.
            atomicMax(reinterpret_cast<long long*>(bound + u), static_cast<long long>(costBits(cost)));
        });
}

// With per-row targets (review: a point-to-point query cost as much as the single-source run): a
// record that costs more than every wanted destination of its source does can improve none of them,
// weights being non-negative, so it is not extended, and the search ends when no record is left to
// extend: the cost of each wanted destination is then final. The records of a wanted destination,
// and those of every prefix of a minimum path to it, cost no more than the bound at any time, so
// they are what the full run finds (same costs, levels and parents). ALL WSHORTEST also extends
// records that cost exactly the bound: a tied path may pass through them.
WeightedResult runWeighted(const RecursiveGraph& g, const RecursiveOptions& o,
    const int64_t* sourceVertex, int64_t numSources, int64_t numVertices, bool dense,
    const WantedPairs& wanted) {
    WeightedResult b;
    b.records.withCost = true;
    b.records.withPath = o.trackPaths && o.mode == RecursiveMode::WEIGHTED_SHORTEST;
    initRecords(b.records, sourceVertex, numSources);
    KeyOf key{numVertices};
    if (dense) {
        b.table.makeDense(static_cast<uint64_t>(numSources) * static_cast<uint64_t>(numVertices));
    }
    b.table.reserve(numSources);
    if (numSources > 0) {
        wInsertSources<<<gridFor(numSources), kBlock, 0, stream().get()>>>(b.table.view(), key,
            sourceVertex, numSources);
        checkLaunch();
    }
    ExpandRule rule{g.nodeMask, false, sourceVertex};
    auto costBound = deviceVector<double>(wanted.on ? numSources : 0);
    std::pair<int64_t, int64_t> wantedKeys{0, 0};
    if (wanted.on) {
        wantedKeys = wantedRange(wanted, numSources);
        wantedCostBounds(wanted, wantedKeys, b.table.view(), b.records.view(), costBound.data(), numSources);
        rule.costBound = costBound.data();
        rule.boundKeepsTies = o.mode == RecursiveMode::ALL_WEIGHTED_SHORTEST;
    }
    int64_t frontierBegin = 0, frontierEnd = numSources;
    int64_t keys = numSources;
    int64_t compactedSize = std::max<int64_t>(numSources, 1); // records after the last compaction
    for (int64_t level = 1; level <= o.upperBound && frontierEnd > frontierBegin; level++) {
        if (o.checkInterrupt) {
            o.checkInterrupt();
        }
        auto expansion = [&] {
            return FrontierExpansion(g, o.direction, b.records, frontierBegin, frontierEnd, rule,
                true, b.records.withPath);
        };
        int64_t base = b.records.size;
        // Pass 1: every candidate lowers its key's best cost. Winners are numbered by their
        // position among the level's candidates (over all pieces).
        // Pass 2: the first candidate (in level order) reaching an improved best cost wins.
        // Pass 3: winners become records.
        // A level that is a single piece is expanded once: its candidates and the table slots
        // pass 1 found for them serve all three passes (nothing is inserted after pass 1, so the
        // slots stay). It used to be expanded twice and its slots looked up twice more
        // (amazon0601, one source: 24.8 -> 19.4 ms). Larger levels are expanded once per pass, a
        // piece at a time.
        auto first = expansion();
        if (first.total() == 0) break;
        if (!dense) {
            keys += first.total();
            b.table.reserve(keys);
        }
        std::optional<Candidates> single;
        auto singleSlots = deviceVector<int64_t>(0);
        if (first.total() <= pieceCandidates()) {
            single = first.next(std::numeric_limits<cudf::size_type>::max());
            singleSlots = deviceVector<int64_t>(single->size);
            if (single->size > 0) {
                wRelax<<<gridFor(single->size), kBlock, 0, stream().get()>>>(b.table.view(), key,
                    b.records.view(), frontierBegin, single->row, single->neighbor, single->edge,
                    single->size, g.weights, g.numEdgeIds, singleSlots.data());
                checkLaunch();
            }
        } else {
            while (!first.done()) {
                auto c = first.next();
                if (c.size == 0) continue;
                auto slots = deviceVector<int64_t>(c.size);
                wRelax<<<gridFor(c.size), kBlock, 0, stream().get()>>>(b.table.view(), key,
                    b.records.view(), frontierBegin, c.row, c.neighbor, c.edge, c.size, g.weights,
                    g.numEdgeIds, slots.data());
                checkLaunch();
            }
        }
        auto t = b.table.view();
        // body(candidates, their position in the level, their table slots)
        auto forEachPiece = [&](auto&& body) {
            if (single) {
                body(*single, int64_t{0}, singleSlots.data());
                return;
            }
            auto again = expansion();
            int64_t offset = 0;
            while (!again.done()) {
                auto c = again.next();
                auto slots = deviceVector<int64_t>(c.size);
                if (c.size > 0) {
                    wFindSlots<<<gridFor(c.size), kBlock, 0, stream().get()>>>(t, key, b.records.view(),
                        frontierBegin, c.row, c.neighbor, c.size, slots.data());
                    checkLaunch();
                }
                body(c, offset, slots.data());
                offset += c.size;
            }
        };
        forEachPiece([&](Candidates& c, int64_t offset, const int64_t* sp) {
            if (c.size == 0) return;
            const int32_t* row = c.row;
            const int64_t* edge = c.edge;
            auto rv = b.records.view();
            const double* weights = g.weights;
            int64_t numIds = g.numEdgeIds;
            int64_t fb = frontierBegin;
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(c.size), [=] __device__(int64_t i) {
                    int64_t p = fb + row[i];
                    int64_t s = sp[i];
                    double cost = candidateCost(rv, p, weights, numIds, edge[i]);
                    if (isinf(cost) || costBits(cost) != t.fields[1][s]) return;
                    int64_t current = t.fields[0][s];
                    if (current != kNone && !(cost < rv.cost[current])) return;
                    atomicMin(reinterpret_cast<long long*>(&t.fields[2][s]),
                        static_cast<long long>(offset + i));
                });
        });
        forEachPiece([&](Candidates& c, int64_t offset, const int64_t* slotPtr) {
            if (c.size == 0) return;
            int64_t* winnerField = t.fields[2];
            auto winners = selectIndices(c.size, [=] __device__(int64_t i) -> bool {
                return winnerField[slotPtr[i]] == offset + i;
            });
            int64_t w = winners.size();
            int64_t at = b.records.size;
            b.records.resize(at + w);
            if (w > 0) {
                wAppend<<<gridFor(w), kBlock, 0, stream().get()>>>(t, b.records.view(),
                    frontierBegin, winners.data(), w, c.row, c.neighbor, c.edge, c.forward,
                    slotPtr, at, static_cast<int32_t>(level), g.weights, g.numEdgeIds);
                checkLaunch();
            }
        });
        frontierBegin = base;
        frontierEnd = b.records.size;
        // Dropping superseded records copies all records: done when they have doubled since the
        // last time, not after every level (amazon0601, one source: 19.3 -> 17.5 ms).
        if (o.mode == RecursiveMode::WEIGHTED_SHORTEST && !o.trackPaths && b.records.size >= 2 * compactedSize) {
            frontierBegin = compactWeightedRecords(b.records, b.table, key, frontierBegin);
            frontierEnd = b.records.size;
            compactedSize = b.records.size;
        }
        if (!dense) {
            // Keys that only lost stay in the table too.
            auto* tableKeys = t.keys;
            keys = thrust::count_if(policy(), tableKeys, tableKeys + b.table.capacity(),
                [] __device__(unsigned long long k) -> bool { return k != kEmptyKey; });
        }
        if (wanted.on) {
            wantedCostBounds(wanted, wantedKeys, b.table.view(), b.records.view(), costBound.data(), numSources);
        }
    }
    return b;
}

// ------------------------------------------------------------------ layered counting (WALK, ALL SHORTEST, ALL WSHORTEST)

enum class LayerFilter : uint8_t { NONE, BFS_LEVEL, TIGHT_COST };

struct LayerFilterParams {
    LayerFilter kind = LayerFilter::NONE;
    PairTableView table; // BFS or weighted table (field 0 = record)
    RecordsView records; // their records
    KeyOf key{0};
    const double* weights = nullptr;
    int64_t numEdgeIds = 0;
    const int64_t* sourceVertex = nullptr; // TIGHT_COST: paths do not come back to the source
};

// D_j: minimum cost of the key over paths with at most j edges (+inf if none).
__device__ double costAtLevel(const LayerFilterParams& f, uint64_t key, int64_t j) {
    int64_t s = f.table.find(key);
    int64_t q = s >= 0 ? f.table.fields[0][s] : kNone;
    while (q != kNone && f.records.level[q] > j) {
        q = f.records.previous[q];
    }
    return q == kNone ? __longlong_as_double(0x7ff0000000000000ll) : f.records.cost[q];
}

__global__ void layerFilter(LayerFilterParams f, RecordsView entries, int64_t frontierBegin,
    const int32_t* row, const int64_t* neighbor, const int64_t* edge, int64_t n, int32_t level,
    uint8_t* keep) {
    GG_GRID_STRIDE(c, n) {
        int64_t p = frontierBegin + row[c];
        int64_t u = entries.source[p];
        bool ok = true;
        if (f.kind == LayerFilter::BFS_LEVEL) {
            // A pair the BFS did not reach has no record: a dense table still has its slot, and a
            // BFS stopped early (per-row targets) leaves the neighbours of its last level unreached.
            int64_t s = f.table.find(f.key(u, neighbor[c]));
            int64_t q = s >= 0 ? f.table.fields[0][s] : kNone;
            ok = q != kNone && f.records.level[q] == level;
        } else if (f.kind == LayerFilter::TIGHT_COST) {
            // Hop-bounded subpath optimality: a j-edge prefix of a minimum path with at most
            // upperBound edges costs D_j of its end.
            ok = false;
            int64_t e = edge[c];
            if (neighbor[c] != f.sourceVertex[u] && e >= 0 && e < f.numEdgeIds) {
                double target = costAtLevel(f, f.key(u, neighbor[c]), level);
                double from = costAtLevel(f, f.key(u, entries.vertex[p]), level - 1);
                ok = !isinf(target) && from + f.weights[e] == target;
            }
        }
        keep[c] = ok ? 1 : 0;
    }
}

__global__ void layerClaim(PairTableView t, KeyOf key, RecordsView entries, int64_t frontierBegin,
    const int64_t* live, int64_t n, const int32_t* row, const int64_t* neighbor, int64_t base,
    int64_t* slots) {
    GG_GRID_STRIDE(i, n) {
        int64_t c = live[i];
        int64_t p = frontierBegin + row[c];
        int64_t s = t.insert(key(entries.source[p], neighbor[c]));
        slots[i] = s;
        atomicMin(reinterpret_cast<long long*>(&t.fields[0][s]), static_cast<long long>(base + i));
    }
}

__global__ void layerAppend(PairTableView t, RecordsView entries, int64_t frontierBegin,
    const int64_t* reps, int64_t numReps, const int64_t* live, const int32_t* row,
    const int64_t* neighbor, const int64_t* slots, int64_t base, int32_t level) {
    GG_GRID_STRIDE(j, numReps) {
        int64_t i = reps[j];
        int64_t c = live[i];
        int64_t p = frontierBegin + row[c];
        int64_t q = base + j;
        entries.source[q] = entries.source[p];
        entries.vertex[q] = neighbor[c];
        entries.level[q] = level;
        entries.count[q] = 0;
        t.fields[0][slots[i]] = q;
    }
}

struct LinksView {
    int64_t* child;
    int64_t* parent;
    int64_t* edge;
    uint8_t* forward;
};

__global__ void layerCount(PairTableView t, RecordsView entries, int64_t frontierBegin,
    const int64_t* live, int64_t n, const int32_t* row, const int64_t* edge,
    const uint8_t* forward, const int64_t* slots, LinksView links, int64_t linkBase) {
    GG_GRID_STRIDE(i, n) {
        int64_t c = live[i];
        int64_t p = frontierBegin + row[c];
        int64_t child = t.fields[0][slots[i]];
        atomicAddSaturating(&entries.count[child], entries.count[p]);
        if (links.child) {
            int64_t l = linkBase + i;
            links.child[l] = child;
            links.parent[l] = p;
            links.edge[l] = edge[c];
            links.forward[l] = forward[c];
        }
    }
}

struct Layers {
    Records entries;
    rmm::device_uvector<int64_t> linkChild = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> linkParent = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> linkEdge = deviceVector<int64_t>(0);
    rmm::device_uvector<uint8_t> linkForward = deviceVector<uint8_t>(0);
    int64_t numLinks = 0;
    // levelStart[k]: first entry of level k + 1. Levels are contiguous in `entries`.
    std::vector<int64_t> levelStart;
    // No key was reached twice so far, so every count is 1.
    bool unitCounts = true;
};

// Sum of the counts of the result entries among [begin, end) (one level >= lowerBound), saturating.
int64_t countOutputPaths(Records& r, int64_t begin, int64_t end, const RecursiveOptions& o,
    const WantedPairs& wanted) {
    const int64_t* source = r.source.data();
    const int64_t* vertex = r.vertex.data();
    const int64_t* count = r.count.data();
    MaskView target = o.targetMask;
    return thrust::transform_reduce(policy(), thrust::make_counting_iterator<int64_t>(begin),
        thrust::make_counting_iterator<int64_t>(end),
        [=] __device__(int64_t q) -> int64_t {
            return target.test(vertex[q]) && wanted.test(source[q], vertex[q]) ? count[q] : 0;
        },
        int64_t{0}, [] __device__(int64_t a, int64_t b) -> int64_t { return a > kCountMax - b ? kCountMax : a + b; });
}

Layers runLayers(const RecursiveGraph& g, const RecursiveOptions& o, const int64_t* sourceVertex,
    int64_t numSources, int64_t numVertices, LayerFilterParams filter, bool keepLinks,
    const WantedPairs& wanted = WantedPairs{}) {
    Layers layers;
    layers.entries.withCount = true;
    layers.entries.withPath = false;
    initRecords(layers.entries, sourceVertex, numSources);
    KeyOf key{numVertices};
    PairTable table({kNone});
    ExpandRule rule{g.nodeMask, false, sourceVertex};
    int64_t frontierBegin = 0, frontierEnd = numSources;
    bool needEdges = keepLinks || filter.kind == LayerFilter::TIGHT_COST;
    // KERN-E10: a WALK with pathLimit stops after the level at which that many result paths are
    // known. Levels are contiguous and come out in order, so the rows are the unlimited result's first.
    const bool limited = o.mode == RecursiveMode::ALL_PATHS && o.pathLimit >= 0;
    int64_t found = limited && o.lowerBound == 0 ? countOutputPaths(layers.entries, 0, numSources, o, wanted) : 0;
    for (int64_t level = 1; level <= o.upperBound && frontierEnd > frontierBegin && !(limited && found >= o.pathLimit);
         level++) {
        if (o.checkInterrupt) {
            o.checkInterrupt();
        }
        FrontierExpansion fe(g, o.direction, layers.entries, frontierBegin, frontierEnd, rule,
            needEdges, keepLinks, level == 1 ? o.firstHopMask : MaskView{});
        int64_t levelBegin = layers.entries.size;
        layers.levelStart.push_back(levelBegin);
        table.clear();
        while (!fe.done()) {
            auto c = fe.next();
            if (c.size == 0) continue;
            rmm::device_uvector<int64_t> live = deviceVector<int64_t>(0);
            if (filter.kind != LayerFilter::NONE) {
                auto keep = deviceVector<uint8_t>(c.size);
                layerFilter<<<gridFor(c.size), kBlock, 0, stream().get()>>>(filter,
                    layers.entries.view(), frontierBegin, c.row, c.neighbor, c.edge, c.size,
                    static_cast<int32_t>(level), keep.data());
                checkLaunch();
                const uint8_t* k = keep.data();
                live = selectIndices(c.size,
                    [=] __device__(int64_t i) -> bool { return k[i] != 0; });
            } else {
                live = deviceVector<int64_t>(c.size);
                thrust::sequence(policy(), live.begin(), live.end(), int64_t{0});
            }
            int64_t n = live.size();
            if (n == 0) continue;
            // This level's keys so far plus this piece. Claims are base + i; keys claimed by
            // earlier pieces of the level hold their (smaller) entry numbers.
            int64_t base = layers.entries.size;
            table.reserve(base - levelBegin + n);
            auto t = table.view();
            auto slots = deviceVector<int64_t>(n);
            layerClaim<<<gridFor(n), kBlock, 0, stream().get()>>>(t, key, layers.entries.view(),
                frontierBegin, live.data(), n, c.row, c.neighbor, base, slots.data());
            checkLaunch();
            const int64_t* slotPtr = slots.data();
            int64_t* claims = t.fields[0];
            auto reps = selectIndices(n, [=] __device__(int64_t i) -> bool {
                return claims[slotPtr[i]] == base + i;
            });
            int64_t w = reps.size();
            layers.unitCounts = layers.unitCounts && w == n;
            layers.entries.resize(base + w);
            if (w > 0) {
                layerAppend<<<gridFor(w), kBlock, 0, stream().get()>>>(t, layers.entries.view(),
                    frontierBegin, reps.data(), w, live.data(), c.row, c.neighbor, slots.data(),
                    base, static_cast<int32_t>(level));
                checkLaunch();
            }
            LinksView links{nullptr, nullptr, nullptr, nullptr};
            if (keepLinks) {
                int64_t total = layers.numLinks + n;
                growTo(layers.linkChild, total);
                growTo(layers.linkParent, total);
                growTo(layers.linkEdge, total);
                growTo(layers.linkForward, total);
                links = {layers.linkChild.data(), layers.linkParent.data(),
                    layers.linkEdge.data(), layers.linkForward.data()};
            }
            layerCount<<<gridFor(n), kBlock, 0, stream().get()>>>(t, layers.entries.view(),
                frontierBegin, live.data(), n, c.row, c.edge, c.forward, slots.data(), links,
                layers.numLinks);
            checkLaunch();
            if (keepLinks) {
                layers.numLinks += n;
            }
        }
        frontierBegin = levelBegin;
        frontierEnd = layers.entries.size;
        if (limited && level >= o.lowerBound) {
            int64_t more = countOutputPaths(layers.entries, frontierBegin, frontierEnd, o, wanted);
            found = found > kCountMax - more ? kCountMax : found + more;
        }
    }
    return layers;
}

// ------------------------------------------------------------------ path materialization

struct PathLists {
    std::unique_ptr<cudf::column> nodes, edges, forward;
};

// Offsets for paths of the given lengths: edges / forward lists have `length` elements, node
// lists max(length - 1, 0).
void pathOffsets(const int64_t* lengths, int64_t n, rmm::device_uvector<int32_t>& edgeOffsets,
    rmm::device_uvector<int32_t>& nodeOffsets, int64_t& numEdges, int64_t& numNodes) {
    auto e64 = deviceVector<int64_t>(n + 1);
    auto n64 = deviceVector<int64_t>(n + 1);
    auto nodeLengths = deviceVector<int64_t>(n);
    thrust::transform(policy(), lengths, lengths + n, nodeLengths.begin(),
        [] __device__(int64_t l) -> int64_t { return l > 0 ? l - 1 : 0; });
    numEdges = exclusiveScanWithTotal(lengths, e64.data(), n);
    numNodes = exclusiveScanWithTotal(nodeLengths.data(), n64.data(), n);
    if (numEdges > std::numeric_limits<cudf::size_type>::max()) {
        throw RuntimeException("recursive extend: materialized paths exceed 2^31 - 1 elements");
    }
    edgeOffsets = deviceVector<int32_t>(n + 1);
    nodeOffsets = deviceVector<int32_t>(n + 1);
    thrust::transform(policy(), e64.begin(), e64.end(), edgeOffsets.begin(),
        [] __device__(int64_t x) -> int32_t { return static_cast<int32_t>(x); });
    thrust::transform(policy(), n64.begin(), n64.end(), nodeOffsets.begin(),
        [] __device__(int64_t x) -> int32_t { return static_cast<int32_t>(x); });
}

__global__ void backtrackPaths(RecordsView r, const int64_t* selected, int64_t n,
    const int32_t* edgeOffsets, const int32_t* nodeOffsets, int64_t* nodes, int64_t* edges,
    uint8_t* forward) {
    GG_GRID_STRIDE(i, n) {
        int64_t cur = selected[i];
        int64_t length = r.level[cur];
        int32_t eo = edgeOffsets[i];
        int32_t no = nodeOffsets[i];
        for (int64_t k = length - 1; k >= 0; k--) {
            edges[eo + k] = r.edge[cur];
            forward[eo + k] = r.forward[cur];
            cur = r.parent[cur];
            if (k >= 1) {
                nodes[no + k - 1] = r.vertex[cur];
            }
        }
    }
}

PathLists buildPathLists(rmm::device_uvector<int32_t>&& edgeOffsets,
    rmm::device_uvector<int32_t>&& nodeOffsets, rmm::device_uvector<int64_t>&& nodes,
    rmm::device_uvector<int64_t>&& edges, rmm::device_uvector<uint8_t>&& forward) {
    auto edgeOffsets2 = deviceVector<int32_t>(edgeOffsets.size());
    GG_CUDA_CHECK(cudaMemcpyAsync(edgeOffsets2.data(), edgeOffsets.data(),
        edgeOffsets.size() * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream().get()));
    PathLists lists;
    lists.nodes = makeList(std::move(nodeOffsets), makeColumn(std::move(nodes),
        cudf::type_id::INT64));
    lists.edges = makeList(std::move(edgeOffsets), makeColumn(std::move(edges),
        cudf::type_id::INT64));
    lists.forward = makeList(std::move(edgeOffsets2), makeColumn(std::move(forward),
        cudf::type_id::BOOL8));
    return lists;
}

// Paths of the selected records by following parent pointers.
PathLists materializeFromParents(Records& records, const int64_t* selected, int64_t n) {
    auto lengths = deviceVector<int64_t>(n);
    const int32_t* level = records.level.data();
    thrust::transform(policy(), selected, selected + n, lengths.begin(),
        [=] __device__(int64_t q) -> int64_t { return level[q]; });
    rmm::device_uvector<int32_t> edgeOffsets = deviceVector<int32_t>(0);
    rmm::device_uvector<int32_t> nodeOffsets = deviceVector<int32_t>(0);
    int64_t numEdges = 0, numNodes = 0;
    pathOffsets(lengths.data(), n, edgeOffsets, nodeOffsets, numEdges, numNodes);
    auto nodes = deviceVector<int64_t>(numNodes);
    auto edges = deviceVector<int64_t>(numEdges);
    auto forward = deviceVector<uint8_t>(numEdges);
    if (n > 0) {
        backtrackPaths<<<gridFor(n), kBlock, 0, stream().get()>>>(records.view(), selected, n,
            edgeOffsets.data(), nodeOffsets.data(), nodes.data(), edges.data(), forward.data());
        checkLaunch();
    }
    return buildPathLists(std::move(edgeOffsets), std::move(nodeOffsets), std::move(nodes),
        std::move(edges), std::move(forward));
}

struct UnrankParams {
    RecordsView entries;
    const int64_t* linkStart; // per entry: first link (sorted by child), numEntries + 1
    const int64_t* linkParent;
    const int64_t* linkEdge;
    const uint8_t* linkForward;
    const int64_t* linkCumulative; // inclusive prefix of parent counts within each child
};

// Output path `item` = rank `rank` among the paths of selected entry `segment`.
struct UnrankWriter {
    UnrankParams p;
    const int64_t* selected;
    const int32_t* edgeOffsets;
    const int32_t* nodeOffsets;
    int64_t* nodes;
    int64_t* edges;
    uint8_t* forward;
    int64_t* pathEntry;

    __device__ void operator()(int64_t item, int64_t segment, int64_t rank) const {
        int64_t cur = selected[segment];
        pathEntry[item] = cur;
        int64_t length = p.entries.level[cur];
        int32_t eo = edgeOffsets[item];
        int32_t no = nodeOffsets[item];
        for (int64_t k = length - 1; k >= 0; k--) {
            int64_t lo = p.linkStart[cur], hi = p.linkStart[cur + 1];
            // First link whose cumulative count exceeds rank.
            int64_t first = lo, last = hi;
            while (first < last) {
                int64_t mid = first + (last - first) / 2;
                if (p.linkCumulative[mid] <= rank) {
                    first = mid + 1;
                } else {
                    last = mid;
                }
            }
            int64_t j = first < hi ? first : hi - 1;
            int64_t before = j > lo ? p.linkCumulative[j - 1] : 0;
            rank -= before;
            edges[eo + k] = p.linkEdge[j];
            forward[eo + k] = p.linkForward[j];
            cur = p.linkParent[j];
            if (k >= 1) {
                nodes[no + k - 1] = p.entries.vertex[cur];
            }
        }
    }
};

// Every path of the selected layered entries (entry counts give the number of paths), one row
// per path in entry order. Also returns, per row, the entry it belongs to.
PathLists materializeLayers(Layers& layers, const int64_t* selected, int64_t numSelected,
    rmm::device_uvector<int64_t>& pathEntry, int64_t maxPaths, int64_t budgetOption) {
    auto& entries = layers.entries;
    int64_t numEntries = entries.size;
    int64_t numLinks = layers.numLinks;
    // Links grouped by child (stable), with per-child inclusive prefix of parent counts.
    auto order = deviceVector<int64_t>(numLinks);
    auto orderAlt = deviceVector<int64_t>(numLinks);
    auto keys = deviceVector<uint64_t>(numLinks);
    auto keysAlt = deviceVector<uint64_t>(numLinks);
    thrust::sequence(policy(), order.begin(), order.end(), int64_t{0});
    const int64_t* child = layers.linkChild.data();
    thrust::transform(policy(), child, child + numLinks, keys.begin(),
        [] __device__(int64_t c) -> uint64_t { return static_cast<uint64_t>(c); });
    stableSortPairs(keys, keysAlt, order, orderAlt, numLinks, bitsFor(numEntries));
    auto parent = deviceVector<int64_t>(numLinks);
    auto edge = deviceVector<int64_t>(numLinks);
    auto forward = deviceVector<uint8_t>(numLinks);
    auto cumulative = deviceVector<int64_t>(numLinks);
    {
        const int64_t* o = order.data();
        const int64_t* lp = layers.linkParent.data();
        const int64_t* le = layers.linkEdge.data();
        const uint8_t* lf = layers.linkForward.data();
        const int64_t* counts = entries.count.data();
        int64_t* pp = parent.data();
        int64_t* pe = edge.data();
        uint8_t* pf = forward.data();
        int64_t* pc = cumulative.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numLinks), [=] __device__(int64_t i) {
                int64_t l = o[i];
                pp[i] = lp[l];
                pe[i] = le[l];
                pf[i] = lf[l];
                pc[i] = counts[lp[l]];
            });
    }
    // Segmented inclusive scan by child, saturating: with maxPaths, counts may have saturated, and
    // only ranks below maxPaths are looked up (exact below the first saturated sum).
    thrust::inclusive_scan_by_key(policy(), keys.begin(), keys.begin() + numLinks,
        cumulative.begin(), cumulative.begin(), thrust::equal_to<uint64_t>(),
        [] __device__(int64_t a, int64_t b) -> int64_t { return a > kCountMax - b ? kCountMax : a + b; });
    auto linkStart = deviceVector<int64_t>(numEntries + 1);
    auto entryIds = thrust::make_counting_iterator<uint64_t>(0);
    thrust::lower_bound(policy(), keys.begin(), keys.begin() + numLinks, entryIds,
        entryIds + numEntries + 1, linkStart.begin());

    // Rows: count of each selected entry, clamped so that the sum cannot wrap: past maxPaths (or
    // past the budget) the rest is not materialized anyway.
    const int64_t budget = budgetOption == 0 ? pathBudget()
                           : budgetOption < 0 ? std::numeric_limits<int64_t>::max()
                                              : budgetOption;
    const int64_t cap = maxPaths >= 0 ? maxPaths
                                      : std::min<int64_t>(budget, std::numeric_limits<cudf::size_type>::max()) + 1;
    auto sizes = deviceVector<int64_t>(numSelected);
    const int64_t* counts = entries.count.data();
    thrust::transform(policy(), selected, selected + numSelected, sizes.begin(),
        [=] __device__(int64_t q) -> int64_t { return counts[q] < cap ? counts[q] : cap; });
    auto rowPrefix = deviceVector<int64_t>(numSelected + 1);
    int64_t numPaths = exclusiveScanWithTotal(sizes.data(), rowPrefix.data(), numSelected);
    if (maxPaths >= 0) {
        numPaths = std::min(numPaths, maxPaths); // the first maxPaths paths, in entry order
    }
    if (numPaths > budget) {
        throwPathBudget("the paths to return from one search", budget);
    }
    if (numPaths > std::numeric_limits<cudf::size_type>::max()) {
        throw RuntimeException("recursive extend: more than 2^31 - 1 paths to materialize");
    }
    auto lengths = deviceVector<int64_t>(numPaths);
    pathEntry = deviceVector<int64_t>(numPaths);
    {
        const int32_t* level = entries.level.data();
        int64_t* lengthPtr = lengths.data();
        auto writer = [=] __device__(int64_t item, int64_t segment, int64_t) {
            lengthPtr[item] = level[selected[segment]];
        };
        forEachSegmentItem(rowPrefix.data(), numSelected, 0, numPaths, writer);
    }
    rmm::device_uvector<int32_t> edgeOffsets = deviceVector<int32_t>(0);
    rmm::device_uvector<int32_t> nodeOffsets = deviceVector<int32_t>(0);
    int64_t numEdges = 0, numNodes = 0;
    pathOffsets(lengths.data(), numPaths, edgeOffsets, nodeOffsets, numEdges, numNodes);
    auto nodes = deviceVector<int64_t>(numNodes);
    auto edges = deviceVector<int64_t>(numEdges);
    auto forwardOut = deviceVector<uint8_t>(numEdges);
    UnrankParams p{entries.view(), linkStart.data(), parent.data(), edge.data(), forward.data(),
        cumulative.data()};
    UnrankWriter writer{p, selected, edgeOffsets.data(), nodeOffsets.data(), nodes.data(),
        edges.data(), forwardOut.data(), pathEntry.data()};
    forEachSegmentItem(rowPrefix.data(), numSelected, 0, numPaths, writer);
    return buildPathLists(std::move(edgeOffsets), std::move(nodeOffsets), std::move(nodes),
        std::move(edges), std::move(forwardOut));
}

// ------------------------------------------------------------------ results per unique source

struct EngineResult {
    rmm::device_uvector<int64_t> source = deviceVector<int64_t>(0); // unique source index
    rmm::device_uvector<int64_t> destination = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> length = deviceVector<int64_t>(0);
    rmm::device_uvector<int64_t> multiplicity = deviceVector<int64_t>(0);
    rmm::device_uvector<double> cost = deviceVector<double>(0);
    PathLists paths;
    int64_t size = 0;
    bool unitMultiplicity = false;
};

// Output records: lowerBound <= level and the destination passes the target mask.
rmm::device_uvector<int64_t> selectOutput(Records& r, int64_t begin, int64_t end,
    const RecursiveOptions& o, const WantedPairs& wanted, const uint8_t* extraKeep = nullptr) {
    const int32_t* level = r.level.data();
    const int64_t* vertex = r.vertex.data();
    const int64_t* source = r.source.data();
    int64_t lb = o.lowerBound;
    int64_t ub = o.upperBound;
    MaskView target = o.targetMask;
    auto sel = selectIndices(end - begin, [=] __device__(int64_t i) -> bool {
        int64_t q = begin + i;
        return level[q] >= lb && level[q] <= ub && target.test(vertex[q]) &&
               (extraKeep == nullptr || extraKeep[q] != 0) && wanted.test(source[q], vertex[q]);
    });
    thrust::transform(policy(), sel.begin(), sel.end(), sel.begin(),
        [=] __device__(int64_t i) -> int64_t { return begin + i; });
    return sel;
}

// Gathers per-record output columns for selected records (null: the n records from `first` on).
void fillFromRecords(EngineResult& out, Records& r, const int64_t* selected, int64_t n,
    const int64_t* multiplicityOrNull, bool withCost, int64_t first = 0) {
    out.size = n;
    out.source = deviceVector<int64_t>(n);
    out.destination = deviceVector<int64_t>(n);
    out.length = deviceVector<int64_t>(n);
    out.multiplicity = deviceVector<int64_t>(n);
    if (withCost) out.cost = deviceVector<double>(n);
    auto rv = r.view();
    int64_t* s = out.source.data();
    int64_t* d = out.destination.data();
    int64_t* l = out.length.data();
    int64_t* m = out.multiplicity.data();
    double* c = withCost ? out.cost.data() : nullptr;
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t i) {
            int64_t q = selected ? selected[i] : first + i;
            s[i] = rv.source[q];
            d[i] = rv.vertex[q];
            l[i] = rv.level[q];
            m[i] = multiplicityOrNull ? multiplicityOrNull[i] : 1;
            if (c) c[i] = rv.cost ? rv.cost[q] : 0.0;
        });
}

// Costs of layered entries from the weighted table.
void fillLayerCosts(EngineResult& out, WeightedResult& w, KeyOf key) {
    auto t = w.table.view();
    auto rv = w.records.view();
    const int64_t* s = out.source.data();
    const int64_t* d = out.destination.data();
    double* c = out.cost.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(out.size), [=] __device__(int64_t i) {
            int64_t slot = t.find(key(s[i], d[i]));
            c[i] = slot >= 0 ? rv.cost[t.fields[0][slot]] : 0.0;
        });
}

EngineResult outputLayers(Layers& layers, const RecursiveOptions& o, const WantedPairs& wanted,
    const uint8_t* extraKeep = nullptr) {
    EngineResult out;
    out.unitMultiplicity = layers.unitCounts;
    if (!o.trackPaths && !extraKeep && !o.targetMask.active() && !wanted.on) {
        // The output is a run of levels: the host knows where it starts and how long it is.
        const int64_t first = o.lowerBound == 0 ? 0
                              : o.lowerBound <= static_cast<int64_t>(layers.levelStart.size())
                                  ? layers.levelStart[static_cast<size_t>(o.lowerBound - 1)]
                                  : layers.entries.size;
        fillFromRecords(out, layers.entries, nullptr, layers.entries.size - first,
            layers.entries.count.data() + first, RecursiveColumns::isWeighted(o.mode), first);
        return out;
    }
    auto selected = selectOutput(layers.entries, 0, layers.entries.size, o, wanted, extraKeep);
    if (!o.trackPaths) {
        auto mult = deviceVector<int64_t>(selected.size());
        const int64_t* counts = layers.entries.count.data();
        thrust::transform(policy(), selected.begin(), selected.end(), mult.begin(),
            [=] __device__(int64_t q) -> int64_t { return counts[q]; });
        fillFromRecords(out, layers.entries, selected.data(), selected.size(), mult.data(),
            RecursiveColumns::isWeighted(o.mode));
        return out;
    }
    // Paths can only be enumerated if no count saturated (with pathLimit only the first ones are).
    const int64_t maxPaths = o.mode == RecursiveMode::ALL_PATHS ? o.pathLimit : -1;
    const int64_t* counts = layers.entries.count.data();
    if (maxPaths < 0) {
        auto saturated = thrust::count_if(policy(), selected.begin(), selected.end(),
            [=] __device__(int64_t q) -> bool { return counts[q] == kCountMax; });
        if (saturated > 0) {
            throw RuntimeException("recursive extend: too many paths to materialize");
        }
    }
    rmm::device_uvector<int64_t> pathEntry = deviceVector<int64_t>(0);
    auto lists = materializeLayers(layers, selected.data(), selected.size(), pathEntry, maxPaths, o.pathBudget);
    fillFromRecords(out, layers.entries, pathEntry.data(), pathEntry.size(), nullptr,
        RecursiveColumns::isWeighted(o.mode));
    out.paths = std::move(lists);
    return out;
}

EngineResult outputRecords(Records& records, const RecursiveOptions& o,
    rmm::device_uvector<int64_t>&& selected) {
    EngineResult out;
    fillFromRecords(out, records, selected.data(), selected.size(), nullptr, records.withCost);
    if (o.trackPaths) {
        out.paths = materializeFromParents(records, selected.data(), selected.size());
    }
    return out;
}

// Current (best) record of every key of a weighted table.
rmm::device_uvector<int64_t> currentWeightedRecords(WeightedResult& w, const RecursiveOptions& o,
    const WantedPairs& wanted) {
    auto t = w.table.view();
    int64_t capacity = static_cast<int64_t>(w.table.capacity());
    auto current = deviceVector<int64_t>(capacity);
    auto end = thrust::copy_if(policy(), t.fields[0], t.fields[0] + capacity, current.begin(),
        [] __device__(int64_t q) -> bool { return q != kNone; });
    current.resize(end - current.begin(), stream());
    thrust::sort(policy(), current.begin(), current.end());
    auto rv = w.records.view();
    int64_t lb = o.lowerBound;
    MaskView target = o.targetMask;
    const int64_t* cur = current.data();
    auto sel = selectIndices(current.size(), [=] __device__(int64_t i) -> bool {
        int64_t q = cur[i];
        return rv.level[q] >= lb && target.test(rv.vertex[q]) && wanted.test(rv.source[q], rv.vertex[q]);
    });
    thrust::transform(policy(), sel.begin(), sel.end(), sel.begin(),
        [=] __device__(int64_t i) -> int64_t { return cur[i]; });
    return sel;
}

EngineResult runEngine(const RecursiveGraph& g, const RecursiveOptions& o,
    const int64_t* sourceVertex, int64_t numSources, int64_t numVertices, bool dense,
    const WantedPairs& wanted) {
    KeyOf key{numVertices};
    switch (o.mode) {
    case RecursiveMode::ALL_PATHS: {
        if (o.semantic == PathSemantic::WALK) {
            auto layers = runLayers(g, o, sourceVertex, numSources, numVertices,
                LayerFilterParams{}, o.trackPaths, wanted);
            return outputLayers(layers, o, wanted);
        }
        auto records = runExplicitPaths(g, o, sourceVertex, numSources, wanted);
        auto selected = selectOutput(records, 0, records.size, o, wanted);
        if (o.pathLimit >= 0 && static_cast<int64_t>(selected.size()) > o.pathLimit) {
            // Each record is one path: the first pathLimit keep every source's first rows.
            selected.resize(o.pathLimit, stream());
        }
        return outputRecords(records, o, std::move(selected));
    }
    case RecursiveMode::SHORTEST: {
        if (dense) {
            auto records = runBfsDense(g, o, sourceVertex, numSources, numVertices, o.trackPaths, wanted);
            auto selected = selectOutput(records, 0, records.size, o, wanted);
            return outputRecords(records, o, std::move(selected));
        }
        auto bfs = runBfs(g, o, sourceVertex, numSources, numVertices, o.trackPaths, false, wanted);
        auto selected = selectOutput(bfs.records, 0, bfs.records.size, o, wanted);
        return outputRecords(bfs.records, o, std::move(selected));
    }
    case RecursiveMode::ALL_SHORTEST: {
        auto bfs = runBfs(g, o, sourceVertex, numSources, numVertices, false, dense, wanted);
        LayerFilterParams f;
        f.kind = LayerFilter::BFS_LEVEL;
        f.table = bfs.table.view();
        f.records = bfs.records.view();
        f.key = key;
        auto layers = runLayers(g, o, sourceVertex, numSources, numVertices, f, o.trackPaths);
        return outputLayers(layers, o, wanted);
    }
    case RecursiveMode::WEIGHTED_SHORTEST: {
        auto w = runWeighted(g, o, sourceVertex, numSources, numVertices, dense, wanted);
        auto selected = currentWeightedRecords(w, o, wanted);
        return outputRecords(w.records, o, std::move(selected));
    }
    case RecursiveMode::ALL_WEIGHTED_SHORTEST: {
        auto w = runWeighted(g, o, sourceVertex, numSources, numVertices, dense, wanted);
        LayerFilterParams f;
        f.kind = LayerFilter::TIGHT_COST;
        f.table = w.table.view();
        f.records = w.records.view();
        f.key = key;
        f.weights = g.weights;
        f.numEdgeIds = g.numEdgeIds;
        f.sourceVertex = sourceVertex;
        auto layers = runLayers(g, o, sourceVertex, numSources, numVertices, f, o.trackPaths);
        // Entries of level k are minimum paths overall iff D_k == D_upperBound.
        auto keep = deviceVector<uint8_t>(layers.entries.size);
        auto ev = layers.entries.view();
        uint8_t* kp = keep.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(layers.entries.size),
            [=] __device__(int64_t q) {
                uint64_t k = f.key(ev.source[q], ev.vertex[q]);
                kp[q] = costAtLevel(f, k, ev.level[q]) ==
                        costAtLevel(f, k, std::numeric_limits<int64_t>::max());
            });
        auto out = outputLayers(layers, o, wanted, keep.data());
        fillLayerCosts(out, w, key);
        return out;
    }
    }
    throw InternalException("recursive extend: unknown mode");
}

// ------------------------------------------------------------------ ID spaces

struct DeviceIdSpace {
    const uint32_t* tables;
    const int64_t* bases;
    int numTables;

    __device__ int64_t toLocal(int64_t id) const {
        uint32_t table = internalIdTable(id);
        int64_t offset = internalIdOffset(id);
        for (int i = 0; i < numTables; i++) {
            if (tables[i] == table) {
                int64_t local = bases[i] + offset;
                return local < bases[i + 1] ? local : -1;
            }
        }
        return -1;
    }
    __device__ int64_t toInternal(int64_t local) const {
        if (local < 0 || local >= bases[numTables]) {
            return -1;
        }
        int lo = 0, hi = numTables; // last i with bases[i] <= local
        while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (bases[mid] <= local) lo = mid; else hi = mid;
        }
        // Skip empty tables sharing the same base.
        while (lo + 1 < numTables && bases[lo + 1] <= local) lo++;
        return makeInternalId(tables[lo], local - bases[lo]);
    }
};

struct DeviceIdSpaceHolder {
    rmm::device_uvector<uint32_t> tables = deviceVector<uint32_t>(0);
    rmm::device_uvector<int64_t> bases = deviceVector<int64_t>(0);
    DeviceIdSpace view;

    explicit DeviceIdSpaceHolder(const IdSpace& s) {
        if (s.bases.size() != s.tables.size() + 1) {
            throw RuntimeException("IdSpace: bases must have one more entry than tables");
        }
        tables = deviceVector<uint32_t>(s.tables.size());
        bases = deviceVector<int64_t>(s.bases.size());
        GG_CUDA_CHECK(cudaMemcpyAsync(tables.data(), s.tables.data(),
            s.tables.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream().get()));
        GG_CUDA_CHECK(cudaMemcpyAsync(bases.data(), s.bases.data(),
            s.bases.size() * sizeof(int64_t), cudaMemcpyHostToDevice, stream().get()));
        // Copies from pageable host memory are staged before cudaMemcpyAsync returns.
        view = {tables.data(), bases.data(), static_cast<int>(s.tables.size())};
    }
};

void translateInPlace(int64_t* values, int64_t n, const DeviceIdSpace& space) {
    thrust::transform(policy(), values, values + n, values,
        [=] __device__(int64_t v) -> int64_t { return space.toInternal(v); });
}

std::unique_ptr<cudf::column> translateColumn(cudf::column_view in, const IdSpace& space,
    bool toInternal) {
    if (in.type().id() != cudf::type_id::INT64) {
        throw RuntimeException("ID translation needs an INT64 column");
    }
    DeviceIdSpaceHolder holder(space);
    auto view = holder.view;
    auto n = in.size();
    auto out = deviceVector<int64_t>(n);
    auto valid = deviceVector<uint8_t>(n);
    const int64_t* data = in.data<int64_t>();
    const uint32_t* nulls = in.nullable() ? in.null_mask() : nullptr;
    auto offset = in.offset();
    int64_t* o = out.data();
    uint8_t* va = valid.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t i) {
            int64_t j = i + offset;
            bool isValid = nulls == nullptr || ((nulls[j >> 5] >> (j & 31)) & 1u);
            int64_t r = -1;
            if (isValid) {
                r = toInternal ? view.toInternal(data[i]) : view.toLocal(data[i]);
            }
            o[i] = r < 0 ? 0 : r;
            va[i] = r >= 0;
        });
    auto validColumn = makeColumn(std::move(valid), cudf::type_id::BOOL8);
    auto [mask, nullCount] = cudf::bools_to_mask(validColumn->view(), stream(),
        gpu::memoryResource());
    auto column = makeColumn(std::move(out), cudf::type_id::INT64);
    if (nullCount > 0) {
        column->set_null_mask(std::move(*mask), nullCount);
    }
    return column;
}

// ------------------------------------------------------------------ fan-out to input rows

std::unique_ptr<cudf::column> listChildTranslated(std::unique_ptr<cudf::column> list,
    const DeviceIdSpace& space) {
    auto contents = list->release();
    auto& child = contents.children[cudf::lists_column_view::child_column_index];
    auto mutableChild = child->mutable_view();
    translateInPlace(mutableChild.data<int64_t>(), mutableChild.size(), space);
    auto rows = static_cast<cudf::size_type>(
        contents.children[cudf::lists_column_view::offsets_column_index]->size() - 1);
    return cudf::make_lists_column(rows,
        std::move(contents.children[cudf::lists_column_view::offsets_column_index]),
        std::move(contents.children[cudf::lists_column_view::child_column_index]), 0,
        rmm::device_buffer{});
}

} // namespace

int64_t pathBudget() {
    if (const char* forced = getenv("GG_RECURSIVE_PATH_BUDGET")) { // tests
        return std::max<int64_t>(1, atoll(forced));
    }
    uint64_t limit = gpu::isInitialized() && gpu::memoryLimit() > 0 ? gpu::memoryLimit() : (uint64_t{1} << 30);
    return std::max<int64_t>(int64_t{1} << 16, static_cast<int64_t>(limit / 256));
}

std::unique_ptr<cudf::column> toLocalIds(cudf::column_view internalIds, const IdSpace& space) {
    return translateColumn(internalIds, space, false);
}

std::unique_ptr<cudf::column> toInternalIds(cudf::column_view localIds, const IdSpace& space) {
    return translateColumn(localIds, space, true);
}

std::unique_ptr<cudf::table> recursiveExtend(const RecursiveGraph& graph,
    cudf::column_view sources, const RecursiveOptions& options,
    const std::optional<RecursiveIds>& ids, const cudf::column_view* targets) {
    const auto& o = options;
    int64_t numVertices = graph.forward.numSources;
    if (graph.forward.numTargets != numVertices || graph.backward.numSources != numVertices ||
        graph.backward.numTargets != numVertices) {
        throw RuntimeException("recursive extend: the graph must have one vertex set");
    }
    bool weighted = RecursiveColumns::isWeighted(o.mode);
    if (o.lowerBound < 0 || o.upperBound < 0) {
        throw RuntimeException("recursive extend: negative bound");
    }
    if (o.upperBound > std::numeric_limits<int32_t>::max()) {
        throw RuntimeException("recursive extend: upper bound too large");
    }
    if (weighted) {
        if (graph.weights == nullptr && graph.numEdgeIds > 0) {
            throw RuntimeException("recursive extend: weighted shortest path without weights");
        }
        if (o.lowerBound > 1) {
            throw NotImplementedException(
                "weighted shortest paths with a lower bound above 1");
        }
        const double* w = graph.weights;
        auto bad = thrust::count_if(policy(), w, w + graph.numEdgeIds,
            [] __device__(double x) -> bool { return !(x >= 0.0); });
        if (bad > 0) {
            throw RuntimeException(
                "recursive extend: weights must be non-negative and not NaN");
        }
    }
    if (sources.type().id() != cudf::type_id::INT64) {
        throw RuntimeException("recursive extend: sources must be INT64");
    }
    if (targets && (targets->type().id() != cudf::type_id::INT64 || targets->size() != sources.size())) {
        throw RuntimeException("recursive extend: targets must be INT64, one per source");
    }

    // Local vertex per input row (-1: no output).
    auto numRows = sources.size();
    std::optional<DeviceIdSpaceHolder> vertexSpace, edgeSpace;
    if (ids) {
        vertexSpace.emplace(ids->vertices);
        if (o.trackPaths) {
            edgeSpace.emplace(ids->edges);
        }
    }
    auto localVertices = [&](const cudf::column_view& column) {
        auto local = deviceVector<int64_t>(numRows);
        const int64_t* data = column.data<int64_t>();
        const uint32_t* nulls = column.nullable() ? column.null_mask() : nullptr;
        auto offset = column.offset();
        bool hasIds = ids.has_value();
        DeviceIdSpace space = hasIds ? vertexSpace->view : DeviceIdSpace{};
        int64_t* rv = local.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numRows), [=] __device__(int64_t i) {
                int64_t j = i + offset;
                bool valid = nulls == nullptr || ((nulls[j >> 5] >> (j & 31)) & 1u);
                int64_t v = !valid ? -1 : hasIds ? space.toLocal(data[i]) : internalIdOffset(data[i]);
                rv[i] = v >= 0 && v < numVertices ? v : -1;
            });
        return local;
    };
    auto rowVertex = localVertices(sources);
    // Per-row targets: a row whose target is null or outside the graph produces nothing, like a row
    // without a source.
    auto rowTarget = deviceVector<int64_t>(0);
    if (targets) {
        rowTarget = localVertices(*targets);
        int64_t* rv = rowVertex.data();
        const int64_t* rt = rowTarget.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numRows), [=] __device__(int64_t i) {
                if (rt[i] < 0) rv[i] = -1;
            });
    }
    // Unique source vertices.
    auto unique = deviceVector<int64_t>(0);
    int64_t numUnique = 0;
    if (numRows == 1) {
        // Nothing to filter, sort or deduplicate. A walk that starts at -1 finds no edges and has
        // no level 0 to report, so it does not even need to wait for the vertex here.
        const bool walkAnyway = o.mode == RecursiveMode::ALL_PATHS &&
                                o.semantic == PathSemantic::WALK && o.lowerBound >= 1;
        numUnique = walkAnyway || readValue(rowVertex.data()) >= 0 ? 1 : 0;
        if (numUnique == 1) {
            unique = std::move(rowVertex);
        }
    } else {
        unique = deviceVector<int64_t>(numRows);
        auto uniqueEnd = thrust::copy_if(policy(), rowVertex.begin(), rowVertex.end(), unique.begin(),
            [] __device__(int64_t v) -> bool { return v >= 0; });
        unique.resize(uniqueEnd - unique.begin(), stream());
        thrust::sort(policy(), unique.begin(), unique.end());
        uniqueEnd = thrust::unique(policy(), unique.begin(), unique.end());
        numUnique = uniqueEnd - unique.begin();
        unique.resize(numUnique, stream());
    }
    // The unique source of every row (-1: none), and with targets the pair each row asks for.
    constexpr uint64_t kNoPair = std::numeric_limits<uint64_t>::max();
    auto rowUnique = deviceVector<int64_t>(numRows > 1 ? numRows : 0);
    if (numRows > 1) {
        const int64_t* rv = rowVertex.data();
        const int64_t* uq = unique.data();
        int64_t* ru = rowUnique.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numRows), [=] __device__(int64_t r) {
                int64_t v = rv[r];
                if (v < 0) {
                    ru[r] = -1;
                    return;
                }
                // Binary search in the sorted unique vertices.
                int64_t lo = 0, hi = numUnique;
                while (lo < hi) {
                    int64_t mid = (lo + hi) / 2;
                    if (uq[mid] < v) lo = mid + 1; else hi = mid;
                }
                ru[r] = lo;
            });
    }
    auto rowPair = deviceVector<uint64_t>(targets ? numRows : 0);
    auto wantedKeys = deviceVector<uint64_t>(0);
    WantedPairs wanted;
    if (targets) {
        if (numUnique > 0 && numVertices > (int64_t{1} << 62) / numUnique) {
            throw RuntimeException("recursive extend: too many (source, target) pairs");
        }
        const int64_t* ru = numRows > 1 ? rowUnique.data() : nullptr;
        const int64_t* rt = rowTarget.data();
        uint64_t* rp = rowPair.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numRows), [=] __device__(int64_t r) {
                int64_t u = ru ? ru[r] : (rt[r] >= 0 ? 0 : -1);
                rp[r] = u < 0 ? kNoPair
                              : static_cast<uint64_t>(u) * static_cast<uint64_t>(numVertices) +
                                    static_cast<uint64_t>(rt[r]);
            });
        wantedKeys = deviceVector<uint64_t>(numRows);
        auto end = thrust::copy_if(policy(), rowPair.begin(), rowPair.end(), wantedKeys.begin(),
            [=] __device__(uint64_t k) -> bool { return k != kNoPair; });
        thrust::sort(policy(), wantedKeys.begin(), end);
        end = thrust::unique(policy(), wantedKeys.begin(), end);
        wantedKeys.resize(end - wantedKeys.begin(), stream());
        wanted.on = true;
        wanted.keys = wantedKeys.data();
        wanted.size = static_cast<int64_t>(wantedKeys.size());
        wanted.numVertices = numVertices;
    }

    // Process unique sources in groups whose keys fit in 63 bits. SHORTEST keeps its visited
    // pairs in a bitmap of groupSize * numVertices bits, at most 1/16 of the memory limit.
    int64_t groupSize = numVertices == 0
                            ? std::max<int64_t>(numUnique, 1)
                            : std::max<int64_t>(1, (int64_t{1} << 62) / numVertices);
    // Engines keeping per-(source, vertex) state use dense arrays for a group of sources when
    // they fit in a share of the memory limit: SHORTEST a visited bit, ALL SHORTEST a record
    // number, the weighted modes a record, a best cost and a winner (8 bytes each).
    bool dense = false;
    const char* denseSetting = getenv("GG_RECURSIVE_DENSE"); // "0": hash tables (for tests)
    bool denseAllowed = (denseSetting == nullptr || std::string(denseSetting) != "0") && !o.deterministic;
    int64_t bitsPerPair = o.mode == RecursiveMode::SHORTEST       ? 1
                          : o.mode == RecursiveMode::ALL_SHORTEST ? 64
                          : weighted                              ? 192
                                                                  : 0;
    if (bitsPerPair > 0 && numVertices > 0 && denseAllowed && numVertices >= o.denseFromVertices) {
        uint64_t limit = gpu::isInitialized() && gpu::memoryLimit() > 0 ? gpu::memoryLimit()
                                                                         : (uint64_t{1} << 30);
        int64_t budgetBits = static_cast<int64_t>(limit / 16 * 8);
        int64_t denseGroup = budgetBits / numVertices / bitsPerPair;
        if (denseGroup >= 1) {
            dense = true;
            groupSize = std::min(groupSize, denseGroup);
        }
    }
    if (o.usedDense) {
        *o.usedDense = dense;
    }
    EngineResult all;
    std::vector<std::unique_ptr<cudf::table>> pieces;
    std::vector<EngineResult> groups;
    candidateEdgesSeen = 0;
    // With targets: the pair of every result, in the order of the results.
    std::vector<rmm::device_uvector<uint64_t>> groupPairs;
    for (int64_t g0 = 0; g0 < numUnique || (g0 == 0 && numUnique == 0); g0 += groupSize) {
        int64_t n = std::min(groupSize, numUnique - g0);
        wanted.sourceBase = g0;
        auto r = runEngine(graph, o, unique.data() + g0, n, numVertices, dense, wanted);
        if (g0 > 0) {
            thrust::transform(policy(), r.source.begin(), r.source.end(), r.source.begin(),
                [=] __device__(int64_t u) -> int64_t { return u + g0; });
        }
        if (targets && numRows > 1) {
            auto pairs = deviceVector<uint64_t>(r.size);
            const int64_t* rs = r.source.data();
            const int64_t* rd = r.destination.data();
            uint64_t* pp = pairs.data();
            thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
                thrust::make_counting_iterator<int64_t>(r.size), [=] __device__(int64_t i) {
                    pp[i] = static_cast<uint64_t>(rs[i]) * static_cast<uint64_t>(numVertices) +
                            static_cast<uint64_t>(rd[i]);
                });
            groupPairs.push_back(std::move(pairs));
        }
        groups.push_back(std::move(r));
        if (numUnique == 0) {
            break;
        }
    }

    // Assemble a per-unique-source table: (u, destination, length, multiplicity[, cost][, paths]).
    std::vector<std::unique_ptr<cudf::table>> groupTables;
    if (o.unitMultiplicity) {
        *o.unitMultiplicity = std::all_of(groups.begin(), groups.end(),
            [](const EngineResult& r) { return r.unitMultiplicity; });
    }
    for (auto& r : groups) {
        if (ids) {
            translateInPlace(r.destination.data(), r.size, vertexSpace->view);
        }
        std::vector<std::unique_ptr<cudf::column>> cols;
        cols.push_back(makeColumn(std::move(r.source), cudf::type_id::INT64));
        cols.push_back(makeColumn(std::move(r.destination), cudf::type_id::INT64));
        cols.push_back(makeColumn(std::move(r.length), cudf::type_id::INT64));
        cols.push_back(makeColumn(std::move(r.multiplicity), cudf::type_id::INT64));
        if (weighted) {
            cols.push_back(makeColumn(std::move(r.cost), cudf::type_id::FLOAT64));
        }
        if (o.trackPaths) {
            if (ids) {
                r.paths.nodes = listChildTranslated(std::move(r.paths.nodes), vertexSpace->view);
                r.paths.edges = listChildTranslated(std::move(r.paths.edges), edgeSpace->view);
            }
            cols.push_back(std::move(r.paths.nodes));
            cols.push_back(std::move(r.paths.edges));
            cols.push_back(std::move(r.paths.forward));
        }
        groupTables.push_back(std::make_unique<cudf::table>(std::move(cols)));
    }
    std::unique_ptr<cudf::table> perUnique;
    if (groupTables.size() == 1) {
        perUnique = std::move(groupTables[0]);
    } else {
        std::vector<cudf::table_view> views;
        for (auto& t : groupTables) views.push_back(t->view());
        perUnique = cudf::concatenate(views, stream(), gpu::memoryResource());
    }
    if (o.candidateEdges) {
        *o.candidateEdges = candidateEdgesSeen;
    }
    groupTables.clear(); // free the pieces before the fan-out copies the rows again
    groups.clear();
    int64_t numResults = perUnique->num_rows();

    if (numRows == 1) {
        // Every result belongs to the one row, in the order the fan-out below would keep.
        auto sourceRow = deviceVector<int32_t>(numResults);
        if (numResults > 0) {
            GG_CUDA_CHECK(cudaMemsetAsync(sourceRow.data(), 0, static_cast<size_t>(numResults) * sizeof(int32_t),
                stream().get()));
        }
        auto columns = perUnique->release();
        columns[0] = makeColumn(std::move(sourceRow), cudf::type_id::INT32);
        return std::make_unique<cudf::table>(std::move(columns));
    }

    // Order results by unique source (stable), then per input row take its source's results; with
    // targets, by (unique source, destination), and a row takes the results of its own pair.
    auto order = deviceVector<int64_t>(numResults);
    auto orderAlt = deviceVector<int64_t>(numResults);
    auto keys = deviceVector<uint64_t>(numResults);
    auto keysAlt = deviceVector<uint64_t>(numResults);
    thrust::sequence(policy(), order.begin(), order.end(), int64_t{0});
    auto rowStart = deviceVector<int64_t>(numRows);
    auto rowSizes = deviceVector<int64_t>(numRows);
    if (targets) {
        int64_t at = 0;
        for (auto& pairs : groupPairs) {
            thrust::copy(policy(), pairs.begin(), pairs.end(), keys.begin() + at);
            at += static_cast<int64_t>(pairs.size());
        }
        groupPairs.clear();
        stableSortPairs(keys, keysAlt, order, orderAlt, numResults,
            bitsFor(std::max<int64_t>(numUnique, 1) * std::max<int64_t>(numVertices, 1) + 1));
        const uint64_t* sorted = keys.data();
        const uint64_t* rp = rowPair.data();
        int64_t* start = rowStart.data();
        int64_t* rs = rowSizes.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numRows), [=] __device__(int64_t r) {
                start[r] = 0;
                rs[r] = 0;
                if (rp[r] == kNoPair) {
                    return;
                }
                int64_t lo = 0, hi = numResults;
                while (lo < hi) {
                    int64_t mid = lo + (hi - lo) / 2;
                    if (sorted[mid] < rp[r]) lo = mid + 1; else hi = mid;
                }
                int64_t first = lo;
                hi = numResults;
                while (lo < hi) {
                    int64_t mid = lo + (hi - lo) / 2;
                    if (sorted[mid] <= rp[r]) lo = mid + 1; else hi = mid;
                }
                start[r] = first;
                rs[r] = lo - first;
            });
    } else {
        const int64_t* resultSource = perUnique->view().column(0).data<int64_t>();
        thrust::transform(policy(), resultSource, resultSource + numResults, keys.begin(),
            [] __device__(int64_t u) -> uint64_t { return static_cast<uint64_t>(u); });
        stableSortPairs(keys, keysAlt, order, orderAlt, numResults, bitsFor(numUnique + 1));
        auto uniqueStart = deviceVector<int64_t>(numUnique + 1);
        auto uniqueIds = thrust::make_counting_iterator<uint64_t>(0);
        thrust::lower_bound(policy(), keys.begin(), keys.begin() + numResults, uniqueIds,
            uniqueIds + numUnique + 1, uniqueStart.begin());
        const int64_t* ru = rowUnique.data();
        const int64_t* us = uniqueStart.data();
        int64_t* start = rowStart.data();
        int64_t* rs = rowSizes.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numRows), [=] __device__(int64_t r) {
                int64_t u = ru[r];
                start[r] = u < 0 ? 0 : us[u];
                rs[r] = u < 0 ? 0 : us[u + 1] - us[u];
            });
    }
    auto rowPrefix = deviceVector<int64_t>(numRows + 1);
    int64_t numOut = exclusiveScanWithTotal(rowSizes.data(), rowPrefix.data(), numRows);
    if (numOut > std::numeric_limits<cudf::size_type>::max()) {
        throw RuntimeException("recursive extend: result exceeds 2^31 - 1 rows");
    }
    auto gatherMap = deviceVector<int32_t>(numOut);
    auto sourceRow = deviceVector<int32_t>(numOut);
    {
        const int64_t* start = rowStart.data();
        const int64_t* ord = order.data();
        int32_t* gm = gatherMap.data();
        int32_t* sr = sourceRow.data();
        auto writer = [=] __device__(int64_t item, int64_t row, int64_t rank) {
            gm[item] = static_cast<int32_t>(ord[start[row] + rank]);
            sr[item] = static_cast<int32_t>(row);
        };
        forEachSegmentItem(rowPrefix.data(), numRows, 0, numOut, writer);
    }
    cudf::column_view mapView(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(numOut), gatherMap.data(), nullptr, 0);
    std::vector<cudf::size_type> rest;
    for (cudf::size_type c = 1; c < perUnique->num_columns(); c++) rest.push_back(c);
    auto gathered = cudf::gather(perUnique->view().select(rest), mapView,
        cudf::out_of_bounds_policy::DONT_CHECK, stream(), gpu::memoryResource());
    auto columns = gathered->release();
    columns.insert(columns.begin(), makeColumn(std::move(sourceRow), cudf::type_id::INT32));
    return std::make_unique<cudf::table>(std::move(columns));
}

// ------------------------------------------------------------------ unified topology

Topology buildUnifiedTopology(const std::vector<TopologyPart>& parts, int64_t numVertices) {
    int64_t total = 0;
    for (auto& p : parts) {
        total += p.topology->forward.numEdges();
    }
    auto src = deviceVector<int64_t>(total);
    auto dst = deviceVector<int64_t>(total);
    auto ids = deviceVector<int64_t>(total);
    int64_t at = 0;
    for (auto& p : parts) {
        auto csr = p.topology->forward.view();
        int64_t e = csr.numEdges;
        if (e == 0) {
            continue;
        }
        // Source of each position: scatter row starts, then max-scan.
        int64_t* s = src.data() + at;
        int64_t* d = dst.data() + at;
        int64_t* id = ids.data() + at;
        GG_CUDA_CHECK(cudaMemsetAsync(s, 0, e * sizeof(int64_t), stream().get()));
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(csr.numSources), [=] __device__(int64_t v) {
                if (csr.offsets[v + 1] > csr.offsets[v]) s[csr.offsets[v]] = v;
            });
        thrust::inclusive_scan(policy(), s, s + e, s,
            [] __device__(int64_t a, int64_t b) -> int64_t { return a > b ? a : b; });
        int64_t fromBase = p.fromBase, toBase = p.toBase, edgeBase = p.edgeBase;
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(e), [=] __device__(int64_t i) {
                s[i] += fromBase;
                d[i] = csr.indices[i] + toBase;
                id[i] = csr.edgeIds[i] + edgeBase;
            });
        at += e;
    }
    EdgeListView edges{src.data(), dst.data(), ids.data(), total};
    return buildTopology(edges, numVertices, numVertices);
}

// KERN-O17: unified topologies built from a topology, kept on it (Topology::attachments).
struct TopologyAttachments {
    struct Unified {
        // The parts' own attachments: they live exactly as long as their topology (readers get a
        // topology through a new aliasing pointer each time, so its control block says nothing).
        std::vector<std::weak_ptr<TopologyAttachments>> parts;
        std::vector<std::array<int64_t, 3>> bases; // fromBase, toBase, edgeBase per part
        int64_t numVertices = 0;
        std::shared_ptr<const Topology> topology;
    };
    std::vector<Unified> unified; // a few: snapshots, other patterns over the same first table
};

namespace {
std::mutex attachmentsMutex;
std::atomic<int64_t> unifiedBuilds{0};
} // namespace

int64_t unifiedTopologyBuilds() {
    return unifiedBuilds.load();
}

std::shared_ptr<const Topology> unifiedTopology(const std::vector<std::shared_ptr<const Topology>>& owners,
    const std::vector<TopologyPart>& parts, int64_t numVertices) {
    if (owners.size() != parts.size() || parts.empty()) {
        throw InternalException("unifiedTopology: one owner per part");
    }
    std::vector<std::array<int64_t, 3>> bases;
    for (const auto& p : parts) {
        bases.push_back({p.fromBase, p.toBase, p.edgeBase});
    }
    // Under attachmentsMutex: every part's attachments (made on first use).
    auto tokens = [&] {
        std::vector<std::shared_ptr<TopologyAttachments>> out;
        for (const auto& o : owners) {
            if (!o->attachments) {
                o->attachments = std::make_shared<TopologyAttachments>();
            }
            out.push_back(o->attachments);
        }
        return out;
    };
    auto same = [&](const TopologyAttachments::Unified& u, const std::vector<std::shared_ptr<TopologyAttachments>>& t) {
        if (u.numVertices != numVertices || u.bases != bases || u.parts.size() != t.size()) {
            return false;
        }
        for (size_t i = 0; i < t.size(); i++) {
            if (u.parts[i].lock() != t[i]) {
                return false;
            }
        }
        return true;
    };
    {
        std::lock_guard lock(attachmentsMutex);
        auto t = tokens();
        for (const auto& u : t[0]->unified) {
            if (same(u, t)) {
                return u.topology;
            }
        }
    }
    std::shared_ptr<const Topology> built;
    {
        // Kept for every reader of these table versions, not counted to the statement that happens to build it
        // (as topologyOf does).
        gpu::QueryMemoryScope shared(nullptr);
        built = std::make_shared<const Topology>(buildUnifiedTopology(parts, numVertices));
    }
    unifiedBuilds++;
    std::lock_guard lock(attachmentsMutex);
    auto t = tokens();
    auto& list = t[0]->unified;
    // Entries whose other parts are gone (an older version of another table) can never match again.
    std::erase_if(list, [](const TopologyAttachments::Unified& u) {
        return std::any_of(u.parts.begin(), u.parts.end(), [](const auto& w) { return w.expired(); });
    });
    if (list.size() >= 4) {
        list.erase(list.begin());
    }
    TopologyAttachments::Unified entry;
    for (const auto& a : t) {
        entry.parts.push_back(a);
    }
    entry.bases = std::move(bases);
    entry.numVertices = numVertices;
    entry.topology = built;
    list.push_back(std::move(entry));
    return built;
}

std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>> idsInRange(cudf::column_view ids, int64_t begin,
    int64_t end) {
    const int64_t* in = ids.data<int64_t>();
    auto picked = selectIndices(ids.size(), [=] __device__(int64_t i) -> bool { return in[i] >= begin && in[i] < end; });
    const int64_t k = static_cast<int64_t>(picked.size());
    auto local = deviceVector<int64_t>(k);
    auto offsets = deviceVector<int64_t>(k);
    const int64_t* p = picked.data();
    int64_t* l = local.data();
    int64_t* o = offsets.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(k),
        [=] __device__(int64_t i) {
            l[i] = in[p[i]];
            o[i] = in[p[i]] - begin;
        });
    return {makeColumn(std::move(local), cudf::type_id::INT64), makeColumn(std::move(offsets), cudf::type_id::INT64)};
}

std::pair<int64_t, int64_t> clampMultiplicities(cudf::mutable_column_view multiplicity, int64_t limit) {
    const int64_t n = multiplicity.size();
    if (n == 0) {
        return {0, 0};
    }
    int64_t* m = multiplicity.data<int64_t>();
    auto prefix = deviceVector<int64_t>(n);
    thrust::inclusive_scan(policy(), m, m + n, prefix.begin(),
        [] __device__(int64_t a, int64_t b) -> int64_t { return a > kCountMax - b ? kCountMax : a + b; });
    const int64_t* incl = prefix.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0), thrust::make_counting_iterator<int64_t>(n),
        [=] __device__(int64_t i) {
            int64_t before = i == 0 ? 0 : incl[i - 1];
            int64_t left = before >= limit ? 0 : limit - before;
            m[i] = m[i] < left ? m[i] : left;
        });
    int64_t rows = thrust::count_if(policy(), m, m + n, [] __device__(int64_t x) -> bool { return x > 0; });
    int64_t total = std::min(readValue(prefix.data() + n - 1), limit);
    return {rows, total};
}

void writeMaskAt(uint8_t* values, cudf::column_view ids, cudf::column_view passes) {
    if (ids.size() != passes.size() || ids.type().id() != cudf::type_id::INT64 ||
        passes.type().id() != cudf::type_id::BOOL8 || ids.nullable()) {
        throw InternalException("writeMaskAt: INT64 ids without nulls and as many BOOL8 values");
    }
    const int64_t* at = ids.data<int64_t>();
    const uint8_t* pass = passes.data<uint8_t>();
    const uint32_t* nulls = passes.nullable() ? passes.null_mask() : nullptr;
    const int64_t offset = passes.offset();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(ids.size()), [=] __device__(int64_t i) {
            int64_t j = i + offset;
            bool valid = nulls == nullptr || ((nulls[j >> 5] >> (j & 31)) & 1u);
            values[at[i]] = valid && pass[i] ? 1 : 0;
        });
}

std::shared_ptr<rmm::device_uvector<uint8_t>> unknownMask(int64_t size) {
    auto values = std::make_shared<rmm::device_uvector<uint8_t>>(static_cast<size_t>(size), stream(), gpu::memoryResource());
    if (size > 0) {
        GG_CUDA_CHECK(cudaMemsetAsync(values->data(), LazyMask::kMaskUnknown, static_cast<size_t>(size), stream().get()));
    }
    return values;
}

} // namespace creekdb::graph
