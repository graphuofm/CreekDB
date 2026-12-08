// ML-04: FastRP and node2vec embeddings on the GPU (see embeddings.h), and their Cypher functions:
//   FASTRP(graph, dimension, iteration_weights, normalization_strength, self_influence, sparsity,
//          rng_seed, weight)                                   -> node, embedding FLOAT[dimension]
//   NODE2VEC(graph, dimension, walk_length, walks_per_node, p, q, window, negatives, epochs,
//            learning_rate, rng_seed, weight)                  -> node, embedding FLOAT[dimension]
//   FASTRP_WRITE / NODE2VEC_WRITE(graph, property, ... the same options, batch_rows)
//       -> the embeddings written as property `property` (FLOAT[dimension], added when missing) of
//          the graph's node tables, in the statement's transaction (ML-06); a vector index on that
//          property follows the new values. Result: one row (node_table, nodes_written).

#include "ml/embeddings.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/logical.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include "creekdb/exception.h"
#include "plugins/loader.h"
#include "graph/detail/device_utils.cuh"
#include "graph/projected_graph.h"
#include "ml/args.h"
#include "ml/features.h"
#include "ml/ml_common.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"
#include "storage/transaction.h"
#include "temporal/counter_rng.h"

namespace creekdb::ml {

using graph::CsrView;
using graph::detail::checkLaunch;
using graph::detail::deviceVector;
using graph::detail::gridFor;
using graph::detail::policy;
using graph::detail::stream;

namespace {

template <typename T>
using DVec = rmm::device_uvector<T>;

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

// What GNN_SAMPLE asks of weights, for the embeddings as well: finite, not negative, a finite sum.
void checkWeights(const double* w, int64_t numEdges, const char* function) {
    if (!w || numEdges == 0) return;
    if (thrust::any_of(policy(), w, w + numEdges, [] __device__(double x) { return !(x >= 0) || isinf(x); })) {
        throw RuntimeException(std::string(function) + ": weights must be finite and non-negative.");
    }
    if (!std::isfinite(thrust::reduce(policy(), w, w + numEdges, 0.0))) {
        throw RuntimeException(std::string(function) + ": the weights are too large, their sum is not finite.");
    }
}

// An embedding with a NaN or an infinity is no result: an error that says what to change.
void checkFinite(const rmm::device_uvector<float>& values, const std::string& message) {
    if (thrust::any_of(policy(), values.begin(), values.end(), [] __device__(float x) { return isnan(x) || isinf(x); })) {
        throw RuntimeException(message);
    }
}

// ---- FastRP

__global__ void propagateMean(CsrView csr, const double* w, const float* in, float* out, int32_t d) {
    for (int64_t v = blockIdx.x; v < csr.numSources; v += gridDim.x) {
        const int64_t s = csr.offsets[v], e = csr.offsets[v + 1];
        for (int32_t j = threadIdx.x; j < d; j += blockDim.x) {
            float acc = 0;
            double total = 0;
            for (int64_t p = s; p < e; ++p) {
                const float wt = w ? static_cast<float>(w[p]) : 1.0f;
                acc += wt * in[csr.indices[p] * d + j];
                total += wt;
            }
            out[v * d + j] = total > 0 ? acc / static_cast<float>(total) : 0.0f;
        }
    }
}

// Row-wise L2 normalisation, one warp per row.
__global__ void normalizeRows(float* x, int64_t rows, int32_t d) {
    const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    const int64_t warps = static_cast<int64_t>(gridDim.x) * blockDim.x / 32;
    for (int64_t r = warp; r < rows; r += warps) {
        float* row = x + r * d;
        float sum = 0;
        for (int32_t j = lane; j < d; j += 32) sum += row[j] * row[j];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (sum > 0) {
            const float inv = 1.0f / sqrtf(sum);
            for (int32_t j = lane; j < d; j += 32) row[j] *= inv;
        }
    }
}

// ---- skip-gram with negative sampling

struct SgnsArgs {
    const int64_t* walks;
    int64_t numWalks;
    int32_t width;
    int32_t d;
    int32_t window;
    int32_t negatives;
    float* in;
    float* out;
    const double* cdf; // inclusive prefix sums of the negative-sampling weights, numVertices of them
    int64_t numVertices;
    uint64_t seed;
    int32_t epoch;
    int32_t epochs;
    float lr0;
    uint64_t stride; // coprime with numWalks
};

// Sum over the block (blockDim a multiple of 32, at most 1024); every thread gets the total.
__device__ float blockSum(float x, float* scratch) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    float total = 0;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) total += scratch[i];
    return total;
}

__device__ int64_t drawWeighted(const double* cdf, int64_t n, double u) {
    const double target = u * cdf[n - 1];
    int64_t lo = 0, hi = n - 1;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (cdf[mid] > target) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

__global__ void sgnsEpoch(SgnsArgs a) {
    __shared__ float scratch[32];
    const int32_t j = threadIdx.x;
    const bool active = j < a.d;
    for (int64_t step = blockIdx.x; step < a.numWalks; step += gridDim.x) {
        // Walks run in a scattered order: walks next to each other start at neighbouring vertex numbers, and
        // blocks working on the same rows at the same time lose each other's updates.
        const int64_t w = static_cast<int64_t>((static_cast<unsigned __int128>(step) * a.stride) % a.numWalks);
        const int64_t* walk = a.walks + w * a.width;
        const float progress = static_cast<float>(static_cast<double>(a.epoch * a.numWalks + step) /
                                                  static_cast<double>(static_cast<int64_t>(a.epochs) * a.numWalks));
        const float lr = a.lr0 * fmaxf(1e-4f, 1.0f - progress);
        for (int32_t i = 0; i < a.width; ++i) {
            const int64_t center = walk[i];
            if (center < 0) break;
            float* vin = a.in + center * a.d;
            for (int32_t off = -a.window; off <= a.window; ++off) {
                const int32_t p = i + off;
                if (off == 0 || p < 0 || p >= a.width) continue;
                const int64_t ctx = walk[p];
                if (ctx < 0) continue;
                // Parameters are read through L2 (__ldcg; an L1 line of an earlier read would be stale) and
                // updated with atomic adds: blocks share rows, and a plain read-modify-write would drop the
                // updates other blocks made in between (fatal for small vertex sets).
                const float xin = active ? __ldcg(vin + j) : 0.0f;
                float grad = 0;
                for (int32_t t = 0; t <= a.negatives; ++t) {
                    int64_t target = ctx;
                    float label = 1.0f;
                    if (t > 0) {
                        const uint64_t key = temporal::counterHash(static_cast<int64_t>(a.seed), a.epoch, w, i, p, t);
                        target = drawWeighted(a.cdf, a.numVertices, temporal::uniform01(key));
                        label = 0.0f;
                        if (target == ctx) continue;
                    }
                    float* vout = a.out + target * a.d;
                    const float xo = active ? __ldcg(vout + j) : 0.0f;
                    const float f = blockSum(xin * xo, scratch);
                    const float sig = f > 6.0f ? 1.0f : f < -6.0f ? 0.0f : 1.0f / (1.0f + expf(-f));
                    const float g = (label - sig) * lr;
                    grad += g * xo;
                    if (active) atomicAdd(vout + j, g * xin);
                }
                if (active) atomicAdd(vin + j, grad);
            }
        }
    }
}

} // namespace

rmm::device_uvector<float> fastRP(const CsrView& csr, const FastRpOptions& o) {
    const int64_t V = csr.numSources;
    const int32_t d = o.dimension;
    if (d <= 0 || d > 4096) throw RuntimeException("FASTRP: dimension must be in 1..4096.");
    if (o.iterationWeights.empty()) throw RuntimeException("FASTRP: iteration_weights must not be empty.");
    if (!(o.sparsity >= 1)) throw RuntimeException("FASTRP: sparsity must be >= 1.");
    checkWeights(o.weights, csr.numEdges, "FASTRP");
    const size_t n = static_cast<size_t>(V) * d;
    auto x = deviceVector<float>(n);
    auto result = deviceVector<float>(n);
    // X0: the sparse random projection, scaled by deg^beta.
    {
        const uint64_t seed = o.rngSeed;
        const double s = o.sparsity, beta = o.normalizationStrength;
        const float scale = static_cast<float>(std::sqrt(s));
        const int64_t* offsets = csr.offsets;
        float* xp = x.data();
        const double self = o.selfInfluence;
        float* rp = result.data();
        thrust::for_each_n(policy(), counting(), static_cast<int64_t>(n), [=] __device__(int64_t k) {
            const int64_t v = k / d, j = k % d;
            const double u = temporal::uniform01(temporal::counterHash(static_cast<int64_t>(seed), v, j));
            float r = u < 0.5 / s ? scale : u < 1.0 / s ? -scale : 0.0f;
            if (beta != 0) {
                const double deg = static_cast<double>(offsets[v + 1] - offsets[v]);
                r *= deg > 0 ? static_cast<float>(pow(deg, beta)) : 0.0f;
            }
            xp[k] = r;
            rp[k] = static_cast<float>(self) * r;
        });
    }
    auto y = deviceVector<float>(n);
    const unsigned blocks = static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>(V, 1), 65535));
    const int threads = std::min(d, 128);
    for (double weight : o.iterationWeights) {
        propagateMean<<<blocks, threads, 0, stream().get()>>>(csr, o.weights, x.data(), y.data(), d);
        checkLaunch();
        normalizeRows<<<gridFor(V * 32), 256, 0, stream().get()>>>(y.data(), V, d);
        checkLaunch();
        const float wt = static_cast<float>(weight);
        thrust::transform(policy(), y.begin(), y.end(), result.begin(), result.begin(),
            [wt] __device__(float a, float b) { return b + wt * a; });
        std::swap(x, y);
    }
    checkFinite(result, "FASTRP: the embedding is not finite: a weight (above 3.4e38) or normalization_strength is too "
                        "large for 32-bit floats.");
    return result;
}

rmm::device_uvector<float> skipGram(const int64_t* walks, int64_t numWalks, int32_t width, int64_t V,
    const Node2VecOptions& o) {
    const int32_t d = o.dimension;
    if (d <= 0 || d > 1024) throw RuntimeException("NODE2VEC: dimension must be in 1..1024.");
    if (o.window < 1 || o.negatives < 0 || o.epochs < 1) {
        throw RuntimeException("NODE2VEC: window >= 1, negatives >= 0 and epochs >= 1 are needed.");
    }
    if (!(o.learningRate > 0) || !std::isfinite(o.learningRate)) {
        throw RuntimeException("NODE2VEC: learning_rate must be a positive number.");
    }
    if (o.negatives > MAX_NEGATIVES || o.epochs > MAX_EPOCHS) {
        throw RuntimeException("NODE2VEC: at most " + std::to_string(MAX_NEGATIVES) + " negatives and " +
                               std::to_string(MAX_EPOCHS) + " epochs.");
    }
    // A context further away than the walk is long does not exist: the kernel's loop over the offsets
    // -window..window runs for every position whatever the walk's length, and at 2^31 - 1 its counter
    // overflows and the loop never ends.
    const int32_t window = std::min(o.window, std::max(width - 1, 1));
    const size_t n = static_cast<size_t>(V) * d;
    auto in = deviceVector<float>(n);
    auto out = deviceVector<float>(n);
    GG_CUDA_CHECK(cudaMemsetAsync(out.data(), 0, n * sizeof(float), stream().get()));
    {
        float* ip = in.data();
        const uint64_t seed = o.rngSeed;
        thrust::for_each_n(policy(), counting(), static_cast<int64_t>(n), [=] __device__(int64_t k) {
            const double u = temporal::uniform01(temporal::counterHash(static_cast<int64_t>(seed), k, 1));
            ip[k] = static_cast<float>((u - 0.5) / d);
        });
    }
    if (V == 0 || numWalks == 0) return in;
    // Negatives: frequency in the walks ^ 0.75 (word2vec's unigram distribution); +1 so every vertex can be drawn.
    auto counts = deviceVector<unsigned long long>(V);
    GG_CUDA_CHECK(cudaMemsetAsync(counts.data(), 0, V * sizeof(unsigned long long), stream().get()));
    {
        unsigned long long* cp = counts.data();
        thrust::for_each_n(policy(), walks, numWalks * width, [=] __device__(int64_t v) {
            if (v >= 0) atomicAdd(cp + v, 1ull);
        });
    }
    auto cdf = deviceVector<double>(V);
    thrust::transform(policy(), counts.begin(), counts.end(), cdf.begin(),
        [] __device__(unsigned long long c) { return pow(static_cast<double>(c) + 1.0, 0.75); });
    thrust::inclusive_scan(policy(), cdf.begin(), cdf.end(), cdf.begin());
    const int threads = ((d + 31) / 32) * 32;
    // A stride near numWalks / golden ratio, coprime with numWalks: consecutive steps land far apart.
    uint64_t stride = static_cast<uint64_t>(static_cast<double>(numWalks) * 0.6180339887) | 1u;
    auto gcd = [](uint64_t x, uint64_t y) { while (y) { const uint64_t t = x % y; x = y; y = t; } return x; };
    while (gcd(stride, static_cast<uint64_t>(numWalks)) != 1) stride += 2;
    // Walks trained at the same time: at most one per 4 vertices (at least 64, at most 4096). Each block reads
    // rows that others are changing; with many more blocks than rows the gradients go stale and quality drops
    // (240 vertices: accuracy 0.72 at 64 blocks, 0.66 at 2400).
    const unsigned blocks = static_cast<unsigned>(
        std::min<int64_t>(numWalks, std::min<int64_t>(4096, std::max<int64_t>(64, V / 4))));
    for (int32_t e = 0; e < o.epochs; ++e) {
        SgnsArgs a{walks, numWalks, width, d, window, o.negatives, in.data(), out.data(), cdf.data(), V, o.rngSeed, e,
            o.epochs, static_cast<float>(o.learningRate), stride};
        sgnsEpoch<<<blocks, threads, 0, stream().get()>>>(a);
        checkLaunch();
        if (o.checkInterrupt) {
            // An epoch is the unit that can be given up: wait for it, then ask the statement.
            gpu::stream().sync();
            o.checkInterrupt();
        }
    }
    checkFinite(in, "NODE2VEC: the embedding is not finite: the training diverged; use a smaller learning_rate.");
    return in;
}

rmm::device_uvector<float> node2vec(const CsrView& csr, const Node2VecOptions& o) {
    const int64_t V = csr.numSources;
    if (o.walkLength < 1 || o.walksPerNode < 1) throw RuntimeException("NODE2VEC: walk_length and walks_per_node must be >= 1.");
    if (o.walkLength > MAX_WALK_LENGTH || o.walksPerNode > MAX_WALKS_PER_NODE) {
        throw RuntimeException("NODE2VEC: walk_length is at most " + std::to_string(MAX_WALK_LENGTH) +
                               " and walks_per_node at most " + std::to_string(MAX_WALKS_PER_NODE) + ".");
    }
    if (!(o.p > 0) || !(o.q > 0)) throw RuntimeException("NODE2VEC: p and q must be > 0.");
    checkWeights(o.weights, csr.numEdges, "NODE2VEC");
    const int64_t numWalks = V * o.walksPerNode;
    auto starts = deviceVector<int64_t>(numWalks);
    thrust::transform(policy(), counting(), counting(numWalks), starts.begin(), [V] __device__(int64_t i) { return i % V; });
    // The walks are cuGraph's (the plug-in libcreekdb_cugraph.so, plugins/plugin_api.h).
    if (csr.numSources != csr.numTargets) {
        throw RuntimeException("NODE2VEC: cuGraph needs one vertex set: the graph's source and target node counts differ");
    }
    const auto& api = plugins::cugraph("NODE2VEC");
    creekdb_plugin_csr pcsr{csr.offsets, csr.indices, csr.numSources, csr.numEdges, o.symmetric ? 1 : 0, 1};
    auto walks = deviceVector<int64_t>(numWalks * (o.walkLength + 1));
    plugins::Error error;
    plugins::check(api.node2vec_walks(static_cast<creekdb_plugin_stream>(stream().get()), &pcsr, o.weights, starts.data(),
                       numWalks, o.walkLength, o.p, o.q, o.rngSeed, walks.data(), error.get()),
        error, "NODE2VEC");
    return skipGram(walks.data(), numWalks, o.walkLength + 1, V, o);
}

// ---- Cypher

namespace {

using processor::BoundTableFunction;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

// Row-major n x d floats as a LIST(FLOAT) column (the layout of FLOAT[d]).
std::unique_ptr<cudf::column> embeddingColumn(rmm::device_uvector<float>&& values, int64_t n, int32_t d) {
    auto offsets = deviceVector<int32_t>(n + 1);
    if (static_cast<int64_t>(n) * d >= (int64_t{1} << 31)) {
        throw RuntimeException("Embeddings of " + std::to_string(n) + " x " + std::to_string(d) +
                               " values do not fit one column (2^31 values).");
    }
    thrust::transform(policy(), counting(), counting(n + 1), offsets.begin(),
        [d] __device__(int64_t i) { return static_cast<int32_t>(i * d); });
    auto offsetColumn = std::make_unique<cudf::column>(std::move(offsets), rmm::device_buffer{}, 0);
    auto child = std::make_unique<cudf::column>(std::move(values), rmm::device_buffer{}, 0);
    return cudf::make_lists_column(static_cast<cudf::size_type>(n), std::move(offsetColumn), std::move(child), 0,
        rmm::device_buffer{0, stream(), gpu::memoryResource()});
}

struct EmbeddingCall {
    bool node2vec = false;
    FastRpOptions fastrp;
    Node2VecOptions n2v;
    std::string weight;
    int32_t dimension() const { return node2vec ? n2v.dimension : fastrp.dimension; }
};

const std::vector<std::string>& optionNames(bool node2vec, bool write) {
    static const std::vector<std::string> fast{"DIMENSION", "ITERATION_WEIGHTS", "NORMALIZATION_STRENGTH",
        "SELF_INFLUENCE", "SPARSITY", "RNG_SEED", "WEIGHT"};
    static const std::vector<std::string> n2v{"DIMENSION", "WALK_LENGTH", "WALKS_PER_NODE", "P", "Q", "WINDOW",
        "NEGATIVES", "EPOCHS", "LEARNING_RATE", "RNG_SEED", "WEIGHT"};
    static std::vector<std::string> fastWrite, n2vWrite;
    if (fastWrite.empty()) {
        fastWrite = fast;
        fastWrite.push_back("BATCH_ROWS");
        n2vWrite = n2v;
        n2vWrite.push_back("BATCH_ROWS");
    }
    return node2vec ? (write ? n2vWrite : n2v) : (write ? fastWrite : fast);
}

EmbeddingCall parseCall(const Args& a, bool node2vec) {
    EmbeddingCall c;
    c.node2vec = node2vec;
    c.weight = a.text("WEIGHT", "");
    if (node2vec) {
        auto& o = c.n2v;
        // Bounds on everything the training time is proportional to (review 3, B-H1): the kernel cannot be
        // interrupted inside an epoch. The window is cut to the walk in skipGram.
        o.dimension = static_cast<int32_t>(a.integerIn("DIMENSION", o.dimension, 1, 1024));
        o.walkLength = static_cast<int32_t>(a.integerIn("WALK_LENGTH", o.walkLength, 1, MAX_WALK_LENGTH));
        o.walksPerNode = static_cast<int32_t>(a.integerIn("WALKS_PER_NODE", o.walksPerNode, 1, MAX_WALKS_PER_NODE));
        o.p = a.number("P", o.p);
        o.q = a.number("Q", o.q);
        o.window = static_cast<int32_t>(a.integerIn("WINDOW", o.window, 1, std::numeric_limits<int32_t>::max()));
        o.negatives = static_cast<int32_t>(a.integerIn("NEGATIVES", o.negatives, 0, MAX_NEGATIVES));
        o.epochs = static_cast<int32_t>(a.integerIn("EPOCHS", o.epochs, 1, MAX_EPOCHS));
        o.learningRate = a.number("LEARNING_RATE", o.learningRate);
        o.rngSeed = static_cast<uint64_t>(a.integer("RNG_SEED", static_cast<int64_t>(o.rngSeed)));
    } else {
        auto& o = c.fastrp;
        o.dimension = static_cast<int32_t>(a.integerIn("DIMENSION", o.dimension, 1, 4096));
        if (const auto* w = a.named("ITERATION_WEIGHTS")) {
            o.iterationWeights.clear();
            if (w->type().id() != TypeID::LIST && w->type().id() != TypeID::ARRAY) {
                throw BinderException("FASTRP: iteration_weights must be a list of numbers.");
            }
            for (const auto& x : w->children()) o.iterationWeights.push_back(numberOf(x, "FASTRP iteration_weights"));
        }
        o.normalizationStrength = a.number("NORMALIZATION_STRENGTH", o.normalizationStrength);
        o.selfInfluence = a.number("SELF_INFLUENCE", o.selfInfluence);
        o.sparsity = a.number("SPARSITY", o.sparsity);
        o.rngSeed = static_cast<uint64_t>(a.integer("RNG_SEED", static_cast<int64_t>(o.rngSeed)));
        if (o.iterationWeights.empty()) throw BinderException("FASTRP: iteration_weights must not be empty.");
    }
    return c;
}

rmm::device_uvector<float> computeEmbedding(const EmbeddingCall& c, const GraphExport& g, processor::ExecContext& ec) {
    const auto csr = csrOf(g);
    if (c.node2vec) {
        auto o = c.n2v;
        o.weights = g.weights;
        o.symmetric = g.symmetric;
        o.checkInterrupt = [&ec] { ec.checkInterrupt(); };
        return node2vec(csr, o);
    }
    auto o = c.fastrp;
    o.weights = g.weights;
    return fastRP(csr, o);
}

void registerEmbedding(const std::string& name, bool node2vec) {
    TableFunction f;
    f.name = name;
    f.minArgs = 1;
    f.maxArgs = 1 + optionNames(node2vec, false).size();
    f.bind = [name, node2vec](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a(name, values, ctx, 1, optionNames(node2vec, false));
        auto projection = graph::bindProjection(ctx, a.string(0, "a projected graph name"));
        auto call = parseCall(a, node2vec);
        Schema schema;
        schema.add("node", TypeID::INTERNAL_ID);
        schema.add("embedding", LogicalType::array(LogicalType(TypeID::FLOAT), static_cast<uint32_t>(call.dimension())));
        BoundTableFunction b;
        b.name = name;
        b.schema = schema;
        b.partialYield = true;
        b.nodeColumns["node"] = graph::projectionDefinition(*projection).nodeTables;
        b.produce = [projection, call, schema](processor::ExecContext& ec) {
            auto resolved = graph::resolveProjection(ec, *projection, call.weight);
            const auto& g = resolved.graph;
            auto emb = computeEmbedding(call, g, ec);
            auto vertices = deviceVector<int64_t>(g.numVertices);
            thrust::sequence(policy(), vertices.begin(), vertices.end());
            std::vector<std::unique_ptr<cudf::column>> cols;
            cols.push_back(gatherNodeIds(g, vertices));
            cols.push_back(embeddingColumn(std::move(emb), g.numVertices, call.dimension()));
            return processor::makeChunk(std::make_unique<cudf::table>(std::move(cols)), schema);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

void registerEmbeddingWrite(const std::string& name, bool node2vec) {
    TableFunction f;
    f.name = name;
    f.minArgs = 2;
    f.maxArgs = 2 + optionNames(node2vec, true).size();
    f.writes = true;
    f.bind = [name, node2vec](const std::vector<Value>& values, const TableFunctionContext& ctx) {
        Args a(name, values, ctx, 2, optionNames(node2vec, true));
        auto projection = graph::bindProjection(ctx, a.string(0, "a projected graph name"));
        const std::string property = a.string(1, "a property name");
        auto call = parseCall(a, node2vec);
        const int64_t batchRows = a.integer("BATCH_ROWS", int64_t{1} << 20);
        const auto type = LogicalType::array(LogicalType(TypeID::FLOAT), static_cast<uint32_t>(call.dimension()));
        const auto& tables = graph::projectionDefinition(*projection).nodeTables;
        for (auto t : tables) {
            const auto& entry = ctx.catalog->getTable(t);
            if (const auto* p = entry.findProperty(property); p && !(p->type == type)) {
                throw BinderException(name + ": property " + entry.name + "." + property + " is " + p->type.toString() +
                                      ", the embeddings are " + type.toString() + ".");
            }
        }
        Schema schema;
        schema.add("node_table", TypeID::STRING);
        schema.add("nodes_written", TypeID::INT64);
        BoundTableFunction b;
        b.name = name;
        b.schema = schema;
        b.estimatedRows = static_cast<double>(tables.size());
        b.produce = [projection, call, property, type, batchRows, schema, tables](processor::ExecContext& ec) {
            if (!ec.transaction) throw RuntimeException("Writing embeddings needs a write transaction.");
            auto resolved = graph::resolveProjection(ec, *projection, call.weight);
            const auto& g = resolved.graph;
            const int32_t d = call.dimension();
            auto emb = computeEmbedding(call, g, ec);
            auto vertices = deviceVector<int64_t>(g.numVertices);
            thrust::sequence(policy(), vertices.begin(), vertices.end());
            auto ids = gatherNodeIds(g, vertices);
            auto embeddings = embeddingColumn(std::move(emb), g.numVertices, d);
            std::vector<std::vector<Value>> rows;
            for (auto t : tables) {
                const auto& entry = ec.reader->catalog().getTable(t);
                const auto* p = entry.findProperty(property);
                catalog::property_id_t pid;
                if (p) {
                    pid = p->id;
                } else {
                    catalog::PropertyDefinition def;
                    def.name = property;
                    def.type = type;
                    def.defaultValue = Value::null(type);
                    pid = ec.transaction->addProperty(t, def);
                }
                // The vertices of this table, as row offsets, and their embeddings.
                auto mask = deviceVector<bool>(g.numVertices);
                const int64_t* ip = ids->view().data<int64_t>();
                const auto table = t;
                thrust::transform(policy(), ip, ip + g.numVertices, mask.begin(),
                    [table] __device__(int64_t id) { return graph::internalIdTable(id) == table; });
                auto maskColumn = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8},
                    static_cast<cudf::size_type>(g.numVertices), mask.release(), rmm::device_buffer{}, 0);
                auto selected = cudf::apply_boolean_mask(cudf::table_view({ids->view(), embeddings->view()}),
                    maskColumn->view(), stream(), gpu::memoryResource());
                auto offsets = deviceVector<int64_t>(selected->num_rows());
                const int64_t* sp = selected->view().column(0).data<int64_t>();
                thrust::transform(policy(), sp, sp + selected->num_rows(), offsets.begin(),
                    [] __device__(int64_t id) { return graph::internalIdOffset(id); });
                auto offsetColumn = int64Column(std::move(offsets));
                writeProperty(ec, t, pid, offsetColumn->view(), selected->view().column(1), batchRows);
                rows.push_back({Value(entry.name), Value(static_cast<int64_t>(selected->num_rows()))});
            }
            return processor::chunkFromRows(schema, rows);
        };
        return b;
    };
    processor::registerTableFunction(std::move(f));
}

[[maybe_unused]] const bool registered = [] {
    registerEmbedding("FASTRP", false);
    registerEmbedding("NODE2VEC", true);
    registerEmbeddingWrite("FASTRP_WRITE", false);
    registerEmbeddingWrite("NODE2VEC_WRITE", true);
    return true;
}();

} // namespace

} // namespace creekdb::ml
