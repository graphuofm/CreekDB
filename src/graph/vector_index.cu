#include "graph/vector_index.h"

#include <cmath>
#include <optional>

#include <thrust/functional.h>
#include <thrust/transform_reduce.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/find.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/transform.hpp>

#include "creekdb/exception.h"
#include "common/log.h"
#include "graph/detail/device_utils.cuh"
#include "graph/own_knn.h"
#include "plugins/loader.h"

namespace creekdb::graph {

using namespace detail;

namespace {

// Device access to a LIST<FLOAT32 / FLOAT64> column.
struct ListAccess {
    const int32_t* offsets; // already shifted by the column offset
    const uint32_t* nulls;  // may be null
    int64_t columnOffset;
    const float* f32;
    const double* f64;

    __device__ bool valid(int64_t r) const {
        int64_t j = r + columnOffset;
        return nulls == nullptr || ((nulls[j >> 5] >> (j & 31)) & 1u);
    }
    __device__ int64_t length(int64_t r) const { return offsets[r + 1] - offsets[r]; }
    __device__ double at(int64_t r, int64_t i) const {
        int64_t p = offsets[r] + i;
        return f32 ? static_cast<double>(f32[p]) : f64[p];
    }
};

ListAccess listAccess(cudf::column_view c, const char* what) {
    if (c.type().id() != cudf::type_id::LIST) {
        throw RuntimeException(std::string(what) + " must be a LIST of FLOAT / DOUBLE");
    }
    cudf::lists_column_view lv(c);
    auto child = lv.child();
    ListAccess a{};
    a.offsets = lv.offsets_begin();
    a.nulls = c.nullable() ? c.null_mask() : nullptr;
    a.columnOffset = c.offset();
    if (child.type().id() == cudf::type_id::FLOAT32) {
        a.f32 = child.data<float>();
    } else if (child.type().id() == cudf::type_id::FLOAT64) {
        a.f64 = child.data<double>();
    } else {
        throw RuntimeException(std::string(what) + " must be a LIST of FLOAT / DOUBLE");
    }
    return a;
}

// Rows that are valid and have the given length.
rmm::device_uvector<int64_t> rowsOfLength(const ListAccess& a, int64_t rows, int64_t dim) {
    auto out = deviceVector<int64_t>(rows);
    auto end = thrust::copy_if(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(rows), out.begin(),
        [=] __device__(int64_t r) -> bool { return a.valid(r) && a.length(r) == dim; });
    out.resize(end - out.begin(), stream());
    return out;
}

// Row-major float matrix of the selected rows; optionally normalized (cosine) or negated.
rmm::device_uvector<float> matrixOf(const ListAccess& a, const rmm::device_uvector<int64_t>& rows,
    int64_t dim, bool normalize, bool negate) {
    int64_t n = rows.size();
    auto m = deviceVector<float>(n * dim);
    const int64_t* rp = rows.data();
    float* mp = m.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t i) {
            int64_t r = rp[i];
            double norm = 1.0;
            if (normalize) {
                double s = 0;
                for (int64_t j = 0; j < dim; j++) s += a.at(r, j) * a.at(r, j);
                norm = s > 0 ? sqrt(s) : 1.0;
            }
            for (int64_t j = 0; j < dim; j++) {
                double x = a.at(r, j) / norm;
                mp[i * dim + j] = static_cast<float>(negate ? -x : x);
            }
        });
    return m;
}

// The indexed vectors as stored for exact distances: the precision of the column they came from.
struct DenseAccess {
    const float* f32;
    const double* f64;
    int64_t dim;
    __device__ double at(int64_t r, int64_t i) const {
        int64_t p = r * dim + i;
        return f32 ? static_cast<double>(f32[p]) : f64[p];
    }
};

// Kuzu's distance between two vectors (COSINE as 1 - similarity unless similarity is asked).
template <typename A, typename B>
__device__ double kuzuDistance(const A& a, int64_t ra, const B& b, int64_t rb,
    int64_t dim, VectorMetric metric, bool cosineSimilarity) {
    double dot = 0, na = 0, nb = 0, sq = 0;
    for (int64_t j = 0; j < dim; j++) {
        double x = a.at(ra, j), y = b.at(rb, j);
        dot += x * y;
        na += x * x;
        nb += y * y;
        sq += (x - y) * (x - y);
    }
    switch (metric) {
    case VectorMetric::COSINE: {
        double denom = sqrt(na) * sqrt(nb);
        double sim = denom > 0 ? dot / denom : 0.0;
        return cosineSimilarity ? sim : 1.0 - sim;
    }
    case VectorMetric::L2:
        return sqrt(sq);
    case VectorMetric::L2SQ:
        return sq;
    case VectorMetric::DOT_PRODUCT:
        return dot;
    }
    return 0;
}

template <typename T>
std::unique_ptr<cudf::column> makeColumn(rmm::device_uvector<T>&& v, cudf::type_id id) {
    auto size = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{id}, size, v.release(),
        rmm::device_buffer{}, 0);
}

// cuVS runs in the plug-in libcreekdb_cuvs.so (plugins/plugin_api.h).
creekdb_plugin_stream pluginStream() {
    return static_cast<creekdb_plugin_stream>(stream().get());
}

// Every query row as a row of a float matrix; rows that are null or of another length are zeros (their
// answers are dropped by the caller).
rmm::device_uvector<float> queryMatrix(const ListAccess& a, int64_t rows, int64_t dim, bool normalize,
    bool negate) {
    auto m = deviceVector<float>(rows * dim);
    float* mp = m.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(rows), [=] __device__(int64_t r) {
            if (!a.valid(r) || a.length(r) != dim) {
                for (int64_t j = 0; j < dim; j++) mp[r * dim + j] = 0.0f;
                return;
            }
            double norm = 1.0;
            if (normalize) {
                double s = 0;
                for (int64_t j = 0; j < dim; j++) s += a.at(r, j) * a.at(r, j);
                norm = s > 0 ? sqrt(s) : 1.0;
            }
            for (int64_t j = 0; j < dim; j++) {
                double x = a.at(r, j) / norm;
                mp[r * dim + j] = static_cast<float>(negate ? -x : x);
            }
        });
    return m;
}

} // namespace

struct VectorIndex::State {
    VectorIndexOptions options;
    int64_t dim = 0;
    int64_t numRows = 0; // rows of the embeddings column
    // FLOAT64 columns keep their values in double for exact distances; FLOAT32 columns use `data`.
    rmm::device_uvector<double> exactData = deviceVector<double>(0);
    bool exactIsDouble = false;
    rmm::device_uvector<float> data = deviceVector<float>(0); // [n, dim] as they are in the column
    rmm::device_uvector<int64_t> rowNode = deviceVector<int64_t>(0);
    // CAGRA searches its own copy when the metric needs normalised rows (the plug-in keeps another, padded
    // to 16 bytes, when the rows are not).
    rmm::device_uvector<float> cagraData = deviceVector<float>(0);
    // Exact search is our own (graph/own_knn.h) over `data` and, for COSINE, these squared row norms.
    rmm::device_uvector<float> norms = deviceVector<float>(0);
    // CAGRA, when the cuVS plug-in is installed: its index over `cagraData` / `data`; freed before them.
    const creekdb_cuvs_api* cuvs = nullptr;
    void* index = nullptr;
    bool cagra = false;

    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State() {
        if (index != nullptr) cuvs->destroy(index);
    }

    int64_t size() const { return static_cast<int64_t>(rowNode.size()); }
    DenseAccess exactAccess() const {
        DenseAccess a{};
        a.dim = dim;
        if (exactIsDouble) {
            a.f64 = exactData.data();
        } else {
            a.f32 = data.data();
        }
        return a;
    }
};

VectorIndex::VectorIndex() : state_(std::make_unique<State>()) {}
VectorIndex::VectorIndex(VectorIndex&&) noexcept = default;
VectorIndex& VectorIndex::operator=(VectorIndex&&) noexcept = default;
VectorIndex::~VectorIndex() = default;

int64_t VectorIndex::size() const {
    return state_->size();
}
int64_t VectorIndex::dimension() const {
    return state_->dim;
}
bool VectorIndex::exact() const {
    return !state_->cagra;
}
VectorMetric VectorIndex::metric() const {
    return state_->options.metric;
}

VectorIndex VectorIndex::build(cudf::column_view embeddings, const VectorIndexOptions& options) {
    return build(embeddings, cudf::column_view{}, options);
}

VectorIndex VectorIndex::build(cudf::column_view embeddings, cudf::column_view nodes,
    const VectorIndexOptions& options) {
    auto a = listAccess(embeddings, "vector index: the embedding column");
    const bool mapped = nodes.type().id() != cudf::type_id::EMPTY;
    if (mapped && (nodes.type().id() != cudf::type_id::INT64 || nodes.size() != embeddings.size() || nodes.has_nulls())) {
        throw RuntimeException("vector index: the node column must be INT64, one per embedding, without nulls");
    }
    VectorIndex index;
    auto& s = *index.state_;
    s.options = options;
    s.numRows = embeddings.size();
    // Dimension: length of the first valid row.
    auto counting = thrust::make_counting_iterator<int64_t>(0);
    auto first = thrust::find_if(policy(), counting, counting + s.numRows,
        [=] __device__(int64_t r) -> bool { return a.valid(r); });
    int64_t firstRow = first - counting;
    if (firstRow < s.numRows) {
        int32_t o[2];
        GG_CUDA_CHECK(cudaMemcpyAsync(o, a.offsets + firstRow, 2 * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream().get()));
        stream().sync();
        s.dim = o[1] - o[0];
    }
    if (s.dim <= 0) {
        s.rowNode = deviceVector<int64_t>(0);
        return index;
    }
    auto rows = rowsOfLength(a, s.numRows, s.dim);
    int64_t n = rows.size();
    int64_t dim = s.dim;
    s.data = matrixOf(a, rows, dim, false, false);
    if (a.f64 != nullptr) {
        // Exact copy in double.
        s.exactIsDouble = true;
        s.exactData = deviceVector<double>(n * dim);
        const int64_t* rp = rows.data();
        double* ed = s.exactData.data();
        thrust::for_each(policy(), counting, counting + n, [=] __device__(int64_t i) {
            for (int64_t j = 0; j < dim; j++) ed[i * dim + j] = a.at(rp[i], j);
        });
    }
    // Exact search (our own brute force) for every size unless the table is above exactThreshold and the cuVS
    // plug-in is installed: then CAGRA. Without the plug-in a large table is searched exactly too.
    bool useCagra = n > options.exactThreshold && plugins::available("cuvs");
    if (n > options.exactThreshold && !useCagra) {
        CREEKDB_LOG(Info, "vector",
            "vector index of " + std::to_string(n) + " vectors: exact search (the cuVS plug-in for CAGRA is not installed)");
    }
    VectorMetric m = options.metric;
    if (!useCagra) {
        if (m == VectorMetric::COSINE) s.norms = knnSquaredNorms(s.data.data(), n, dim);
    } else {
        const auto& api = plugins::cuvs("vector index");
        plugins::Error error;
        s.cuvs = &api; // before the build: ~State destroys an index through it
        const float* source = s.data.data();
        if (m == VectorMetric::COSINE) {
            s.cagraData = matrixOf(a, rows, dim, true, false);
            source = s.cagraData.data();
        }
        const int metric = (m == VectorMetric::COSINE || m == VectorMetric::DOT_PRODUCT) ? CREEKDB_VECTOR_INNER_PRODUCT
                                                                                         : CREEKDB_VECTOR_L2;
        plugins::check(api.cagra_build(pluginStream(), source, n, dim, metric, options.graphDegree,
                           options.intermediateGraphDegree, &s.index, error.get()),
            error, "vector index");
        s.cagra = true;
        if (dim % 4 != 0) {
            s.cagraData = deviceVector<float>(0); // the plug-in searches a copy padded to 16-byte rows
        }
    }
    if (mapped) {
        // Index row -> node offset through the caller's map.
        const int64_t* np = nodes.data<int64_t>();
        int64_t* rp = rows.data();
        thrust::for_each(policy(), counting, counting + n, [=] __device__(int64_t i) { rp[i] = np[rp[i]]; });
    }
    s.rowNode = std::move(rows);
    return index;
}

namespace {

// The k nearest index rows of every query row into slots [q * stride + first, + kk): node offset (-1: no
// candidate) and exact distance.
void candidates(const VectorIndex::State& s, const ListAccess& q, int64_t numQueries, int64_t kk,
    const VectorIndex::SearchOptions& o, bool applyRemoved, int64_t stride, int64_t first, int64_t* slotNode,
    double* slotDistance);

} // namespace

std::unique_ptr<cudf::table> VectorIndex::search(cudf::column_view queries, int64_t k,
    MaskView filter, int32_t table, int64_t efSearch) const {
    SearchOptions o;
    o.filter = filter;
    o.table = table;
    o.efSearch = efSearch;
    return search(queries, k, o);
}

std::unique_ptr<cudf::table> VectorIndex::search(cudf::column_view queries, int64_t k,
    const SearchOptions& o) const {
    auto& s = *state_;
    const State* d = o.delta && o.delta->state_->size() > 0 ? o.delta->state_.get() : nullptr;
    auto q = listAccess(queries, "vector search: the query column");
    if (d && s.size() > 0 && (d->dim != s.dim || d->options.metric != s.options.metric)) {
        throw RuntimeException("vector search: the delta has " + std::to_string(d->dim) +
                               " elements per vector, the index has " + std::to_string(s.dim));
    }
    const int64_t dim = s.size() > 0 ? s.dim : (d ? d->dim : 0);
    const int64_t numQueries = queries.size();
    const int64_t kBase = std::min<int64_t>(k, s.size());
    const int64_t kDelta = d ? std::min<int64_t>(k, d->size()) : 0;
    const int64_t stride = kBase + kDelta;
    const int64_t total = numQueries * stride;
    auto outQuery = deviceVector<int32_t>(0);
    auto outNode = deviceVector<int64_t>(0);
    auto outDistance = deviceVector<double>(0);
    if (total > 0 && k > 0) {
        if (total > std::numeric_limits<int32_t>::max()) {
            throw RuntimeException("vector search: too many queries for one call");
        }
        auto slotQuery = deviceVector<int32_t>(total);
        auto slotNode = deviceVector<int64_t>(total);
        auto slotDistance = deviceVector<double>(total);
        if (kBase > 0) candidates(s, q, numQueries, kBase, o, true, stride, 0, slotNode.data(), slotDistance.data());
        if (kDelta > 0) candidates(*d, q, numQueries, kDelta, o, false, stride, kBase, slotNode.data(), slotDistance.data());
        // Each query's slots stay together (a slot without a candidate sorts last within its query), so
        // after the sort a slot's rank in its query is its position modulo the stride.
        int32_t* sq = slotQuery.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(total),
            [=] __device__(int64_t i) { sq[i] = static_cast<int32_t>(i / stride); });
        auto rows = thrust::make_zip_iterator(slotQuery.begin(), slotDistance.begin(), slotNode.begin());
        thrust::sort(policy(), rows, rows + total,
            [] __device__(const auto& x, const auto& y) -> bool {
                if (cuda::std::get<0>(x) != cuda::std::get<0>(y))
                    return cuda::std::get<0>(x) < cuda::std::get<0>(y);
                const bool xv = cuda::std::get<2>(x) >= 0, yv = cuda::std::get<2>(y) >= 0;
                if (xv != yv) return xv;
                // A NaN distance ranks after every number (review ownknn #4: `!=` then `<` is no strict weak
                // order once a NaN is in), then the lower node.
                const double dx = cuda::std::get<1>(x), dy = cuda::std::get<1>(y);
                const bool xn = isnan(dx), yn = isnan(dy);
                if (xn != yn) return yn;
                if (!xn && dx != dy) return dx < dy;
                return cuda::std::get<2>(x) < cuda::std::get<2>(y);
            });
        // Output position of every kept slot, and in one read: how many are kept, and the length of a
        // query vector that is not the index's (a NULL query has no answer rows; another length is a
        // mistake, so say which: review M1).
        auto position = deviceVector<int32_t>(total);
        auto status = deviceVector<int64_t>(2);
        const int64_t* sn = slotNode.data();
        int32_t* pp = position.data();
        thrust::transform(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(total), position.begin(),
            [=] __device__(int64_t i) -> int32_t { return (i % stride) < k && sn[i] >= 0 ? 1 : 0; });
        thrust::inclusive_scan(policy(), position.begin(), position.end(), position.begin());
        int64_t* st = status.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numQueries + 1), [=] __device__(int64_t r) {
                if (r == numQueries) {
                    st[0] = pp[total - 1];
                } else if (r == 0) {
                    // One thread looks at the lengths: a batch has few queries and this keeps it to one kernel.
                    int64_t bad = -1;
                    for (int64_t i = 0; i < numQueries; i++) {
                        if (q.valid(i) && q.length(i) != dim && q.length(i) > bad) bad = q.length(i);
                    }
                    st[1] = bad;
                }
            });
        int64_t host[2];
        GG_CUDA_CHECK(cudaMemcpyAsync(host, status.data(), sizeof(host), cudaMemcpyDeviceToHost, stream().get()));
        stream().sync();
        if (host[1] >= 0) {
            throw RuntimeException("vector search: a query vector has " + std::to_string(host[1]) +
                                   " elements, the index has " + std::to_string(dim));
        }
        const int64_t kept = host[0];
        outQuery = deviceVector<int32_t>(kept);
        outNode = deviceVector<int64_t>(kept);
        outDistance = deviceVector<double>(kept);
        int32_t* oq = outQuery.data();
        int64_t* on = outNode.data();
        double* od = outDistance.data();
        const double* sd = slotDistance.data();
        const int32_t table = o.table;
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(total), [=] __device__(int64_t i) {
                if ((i % stride) < k && sn[i] >= 0) {
                    int64_t at = pp[i] - 1;
                    oq[at] = sq[i];
                    on[at] = table >= 0 ? makeInternalId(static_cast<uint32_t>(table), sn[i]) : sn[i];
                    od[at] = sd[i];
                }
            });
    } else if (numQueries > 0 && dim > 0) {
        const int64_t bad = thrust::transform_reduce(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(numQueries),
            [=] __device__(int64_t r) -> int64_t { return q.valid(r) && q.length(r) != dim ? q.length(r) : -1; },
            int64_t{-1}, thrust::maximum<int64_t>());
        if (bad >= 0) {
            throw RuntimeException("vector search: a query vector has " + std::to_string(bad) +
                                   " elements, the index has " + std::to_string(dim));
        }
    }
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(makeColumn(std::move(outQuery), cudf::type_id::INT32));
    cols.push_back(makeColumn(std::move(outNode), cudf::type_id::INT64));
    cols.push_back(makeColumn(std::move(outDistance), cudf::type_id::FLOAT64));
    return std::make_unique<cudf::table>(std::move(cols));
}

namespace {

void candidates(const VectorIndex::State& s, const ListAccess& q, int64_t numQueries, int64_t kk,
    const VectorIndex::SearchOptions& o, bool applyRemoved, int64_t stride, int64_t first, int64_t* slotNode,
    double* slotDistance) {
    const int64_t n = s.size();
    const int64_t dim = s.dim;
    const VectorMetric m = s.options.metric;
    // Candidate filter as a bitset over index rows.
    const MaskView filter = o.filter;
    const MaskView removed = applyRemoved ? o.removed : MaskView{};
    const bool filtered = filter.active() || removed.active();
    const int64_t words = (n + 31) / 32;
    auto bits = deviceVector<uint32_t>(filtered ? words : 0);
    const int64_t* rn = s.rowNode.data();
    if (filtered) {
        uint32_t* bp = bits.data();
        thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
            thrust::make_counting_iterator<int64_t>(words), [=] __device__(int64_t w) {
                uint32_t word = 0;
                for (int b = 0; b < 32; b++) {
                    int64_t r = w * 32 + b;
                    if (r < n && filter.test(rn[r]) && !(removed.active() && removed.test(rn[r]))) word |= 1u << b;
                }
                bp[w] = word;
            });
    }
    auto neighbors = deviceVector<int64_t>(numQueries * kk);
    {
        const bool cagra = s.cagra;
        auto qm = queryMatrix(q, numQueries, dim, cagra && m == VectorMetric::COSINE, m == VectorMetric::DOT_PRODUCT);
        plugins::Error error;
        if (cagra) {
            plugins::check(s.cuvs->search(pluginStream(), s.index, qm.data(), numQueries, dim, kk,
                               filtered ? bits.data() : nullptr, o.efSearch, o.deterministic ? 1 : 0, neighbors.data(),
                               error.get()),
                error, "vector search");
        } else {
            // The same ranking cuVS's brute force had: DOT_PRODUCT's queries are negated, so the largest inner
            // product with them is the smallest dot product.
            const KnnMetric km = m == VectorMetric::COSINE ? KnnMetric::COSINE
                                 : m == VectorMetric::DOT_PRODUCT ? KnnMetric::INNER_PRODUCT
                                                                  : KnnMetric::L2;
            bruteForceKnn(s.data.data(), s.norms.data(), n, dim, km, qm.data(), numQueries, kk,
                filtered ? bits.data() : nullptr, neighbors.data());
        }
    }
    // Keep real candidates (filters and short candidate lists leave holes) and compute the exact Kuzu
    // distance in double. The buffers above are freed after these kernels were issued: a free is an
    // ordering point of the stream.
    const int64_t* np = neighbors.data();
    const uint32_t* bp = filtered ? bits.data() : nullptr;
    auto ex = s.exactAccess();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(numQueries * kk), [=] __device__(int64_t i) {
            const int64_t qi = i / kk;
            const int64_t slot = qi * stride + first + i % kk;
            const int64_t r = np[i];
            const bool ok = r >= 0 && r < n && q.valid(qi) && q.length(qi) == dim &&
                            (bp == nullptr || ((bp[r >> 5] >> (r & 31)) & 1u));
            slotNode[slot] = ok ? rn[r] : -1;
            slotDistance[slot] = ok ? kuzuDistance(q, qi, ex, r, dim, m, false) : 0.0;
        });
}

} // namespace

std::unique_ptr<cudf::column> rowDistance(cudf::column_view a, cudf::column_view b,
    VectorMetric metric) {
    if (a.size() != b.size()) {
        throw RuntimeException("rowDistance: columns differ in length");
    }
    auto la = listAccess(a, "rowDistance: first argument");
    auto lb = listAccess(b, "rowDistance: second argument");
    int64_t n = a.size();
    auto out = deviceVector<double>(n);
    auto valid = deviceVector<uint8_t>(n);
    double* op = out.data();
    uint8_t* vp = valid.data();
    thrust::for_each(policy(), thrust::make_counting_iterator<int64_t>(0),
        thrust::make_counting_iterator<int64_t>(n), [=] __device__(int64_t r) {
            bool ok = la.valid(r) && lb.valid(r) && la.length(r) == lb.length(r);
            vp[r] = ok;
            op[r] = ok ? kuzuDistance(la, r, lb, r, la.length(r), metric, true) : 0.0;
        });
    auto validColumn = makeColumn(std::move(valid), cudf::type_id::BOOL8);
    auto [mask, nullCount] = cudf::bools_to_mask(validColumn->view(), stream(),
        gpu::memoryResource());
    auto column = makeColumn(std::move(out), cudf::type_id::FLOAT64);
    if (nullCount > 0) {
        column->set_null_mask(std::move(*mask), nullCount);
    }
    return column;
}

} // namespace creekdb::graph
