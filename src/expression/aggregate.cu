// FN-AGG, EXP-16: COUNT(*), COUNT, SUM, AVG, MIN, MAX, COLLECT and their DISTINCT variants as cuDF
// groupby aggregations with mergeable partial states.

#include "expression/aggregate.h"

#include <algorithm>
#include <optional>

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/sorting.hpp>
#include <cudf/sorting.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/copy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include "common/cudf_types.h"
#include "common/fast_column.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/exact_sum.h"
#include "expression/detail/kernels.cuh"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "expression/detail/exact_average.cuh"
#include "creekdb/exception.h"

namespace creekdb {

enum class AggKind { COUNT_STAR, COUNT, SUM, AVG, MIN, MAX, COLLECT, COLLECT_ALL };

// Built-in aggregates map onto cuDF groupby aggregations directly.
class BuiltinAggregate final : public AggregateImpl {
public:
    explicit BuiltinAggregate(AggKind kind) : kind(kind) {}
    AggKind kind;

    std::vector<std::unique_ptr<cudf::column>> partial(const Expr&, cudf::column_view,
        cudf::column_view) const override {
        throw InternalException("BuiltinAggregate::partial");
    }
    std::vector<std::unique_ptr<cudf::column>> merge(const Expr&,
        const std::vector<cudf::column_view>&, cudf::column_view) const override {
        throw InternalException("BuiltinAggregate::merge");
    }
    std::unique_ptr<cudf::column> finalize(const Expr&,
        std::vector<std::unique_ptr<cudf::column>>) const override {
        throw InternalException("BuiltinAggregate::finalize");
    }
};

namespace {

using GroupbyAgg = std::unique_ptr<cudf::groupby_aggregation>;

const BuiltinAggregate* builtin(const Expr& agg) {
    return dynamic_cast<const BuiltinAggregate*>(agg.aggregate->impl.get());
}

AggKind kindOf(const Expr& agg) {
    return builtin(agg)->kind;
}

const LogicalType& argType(const Expr& agg) {
    static const LogicalType none;
    return agg.children.empty() ? none : agg.children[0]->type;
}

// SUM / AVG over FLOAT / DOUBLE: the correctly rounded sum (detail/exact_sum.h), so that results do not
// depend on the order rows arrive in (EE-34) or on how memory split them (EE-30).
bool floatSum(const Expr& agg) {
    if (!builtin(agg) || agg.children.empty()) {
        return false;
    }
    const auto k = kindOf(agg);
    const auto t = agg.children[0]->type.id();
    return (k == AggKind::SUM || k == AggKind::AVG) && (t == TypeID::FLOAT || t == TypeID::DOUBLE);
}

// Aggregates whose DISTINCT variant needs the set of values.
bool usesSet(const Expr& agg) {
    const auto k = kindOf(agg);
    return agg.distinct && (k == AggKind::COUNT || k == AggKind::SUM || k == AggKind::AVG ||
                               k == AggKind::COLLECT);
}

// The type SUM accumulates in: integers exactly as DECIMAL128, floats as DOUBLE, decimals as
// DECIMAL128 of the same scale.
cudf::data_type sumType(const LogicalType& t) {
    if (t.isInteger()) {
        return cudf::data_type{cudf::type_id::DECIMAL128, 0};
    }
    if (t.id() == TypeID::DECIMAL) {
        return cudf::data_type{cudf::type_id::DECIMAL128, -static_cast<int32_t>(t.scale())};
    }
    return cudf::data_type{cudf::type_id::FLOAT64};
}

std::unique_ptr<cudf::column> castTo(cudf::column_view v, cudf::data_type t) {
    if (v.type() == t) {
        return std::make_unique<cudf::column>(v, gpu::stream(), gpu::memoryResource());
    }
    return cudf::cast(v, t, gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> toInt64(cudf::column_view v) {
    return castTo(v, cudf::data_type{cudf::type_id::INT64});
}

constexpr int64_t COUNT_MAX = std::numeric_limits<int64_t>::max();
constexpr const char* COUNT_OVERFLOW = "The count of paths does not fit in INT64.";

// G-25: the sum of path multiplicities (weights are counts, never negative; a count that
// saturated is INT64_MAX). An INT64 sum wraps silently, so a count of walks past 2^63-1 used to
// come back as some other number. One kernel and one wait; a second pass only when the largest
// weight times the rows could pass 2^63.
int64_t checkedWeightSum(cudf::column_view weights) {
    const auto total = gpu::countTotal(weights);
    if (!total) {
        throw OverflowException(COUNT_OVERFLOW);
    }
    return *total;
}

// KERN-A1: the values a groupby sums into a COUNT state, in the partial phase (path
// multiplicities) and when partial counts of several chunks are merged. All are counts, never
// negative. A saturated count (INT64_MAX) is an error right away. When no group's sum can pass
// INT64 (largest value times rows fits: one kernel, one wait) the column is summed as it is;
// otherwise as DECIMAL128, exactly, and narrowCountSums turns the result back into INT64.
cudf::column_view countSumValues(cudf::column_view values, std::vector<std::unique_ptr<cudf::column>>& owned) {
    if (values.size() == 0 || values.type().id() != cudf::type_id::INT64) {
        return values;
    }
    if (values.null_count() == 0) {
        const auto stats = gpu::int64Stats(values);
        if (stats.max == COUNT_MAX) {
            throw OverflowException(COUNT_OVERFLOW);
        }
        if (stats.max <= COUNT_MAX / values.size()) {
            return values;
        }
    }
    owned.push_back(castTo(values, cudf::data_type{cudf::type_id::DECIMAL128, 0}));
    return owned.back()->view();
}

// DECIMAL128 sums of countSumValues -> INT64; a count of INT64_MAX or more is an error.
std::unique_ptr<cudf::column> narrowCountSums(cudf::column_view sums) {
    auto in = kernels::inColumn<__int128>(sums);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, sums.size(),
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            const __int128 v = in[i];
            if (v >= COUNT_MAX || v < 0) {
                err.raise(i);
                return false;
            }
            out = static_cast<int64_t>(v);
            return true;
        });
    if (flag.check()) {
        throw OverflowException(COUNT_OVERFLOW);
    }
    return result;
}

// A COUNT state as the groupby returned it: INT32 counts and DECIMAL128 sums (countSumValues) to INT64.
std::unique_ptr<cudf::column> countState(std::unique_ptr<cudf::column> col) {
    if (col->type().id() == cudf::type_id::DECIMAL128) {
        return narrowCountSums(col->view());
    }
    return col->type().id() == cudf::type_id::INT32 ? toInt64(col->view()) : std::move(col);
}

// A state column of a built-in aggregate as the groupby returned it: counts come back as INT32,
// sums of countSumValues as DECIMAL128; both become INT64.
std::unique_ptr<cudf::column> normalizedState(const Expr& agg, std::unique_ptr<cudf::column> col) {
    const auto kind = kindOf(agg);
    if ((kind == AggKind::COUNT || kind == AggKind::COUNT_STAR) && !usesSet(agg)) {
        return countState(std::move(col));
    }
    if (kind == AggKind::AVG && col->type().id() == cudf::type_id::INT32) {
        return toInt64(col->view());
    }
    return col;
}

// Values column and aggregations of the partial phase for one aggregate. `owned` keeps converted
// inputs alive until the groupby ran.
void partialRequest(const AggregateInput& in, cudf::column_view anyColumn,
    std::vector<cudf::groupby::aggregation_request>& requests,
    std::vector<std::unique_ptr<cudf::column>>& owned) {
    const Expr& agg = *in.aggregate;
    const auto kind = kindOf(agg);
    auto add = [&](cudf::column_view values, GroupbyAgg a) {
        cudf::groupby::aggregation_request r;
        r.values = values;
        r.aggregations.push_back(std::move(a));
        requests.push_back(std::move(r));
    };
    const bool weighted = in.weights.type().id() == cudf::type_id::INT64;
    if (kind == AggKind::COUNT_STAR) {
        if (weighted) {
            add(countSumValues(in.weights, owned), cudf::make_sum_aggregation<cudf::groupby_aggregation>());
            return;
        }
        add(anyColumn, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
        return;
    }
    if (kind == AggKind::COUNT && !agg.distinct && weighted) {
        // Rows with a NULL argument count zero.
        cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream());
        auto valid = cudf::is_valid(in.argument, gpu::stream(), gpu::memoryResource());
        owned.push_back(cudf::copy_if_else(in.weights, zero, valid->view(), gpu::stream(), gpu::memoryResource()));
        add(countSumValues(owned.back()->view(), owned), cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        return;
    }
    if (usesSet(agg)) {
        add(in.argument, cudf::make_collect_set_aggregation<cudf::groupby_aggregation>(
                             cudf::null_policy::EXCLUDE, cudf::null_equality::EQUAL,
                             cudf::nan_equality::ALL_EQUAL));
        return;
    }
    switch (kind) {
    case AggKind::COUNT:
        add(in.argument, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
        break;
    case AggKind::SUM:
        owned.push_back(castTo(in.argument, sumType(argType(agg))));
        add(owned.back()->view(), cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        break;
    case AggKind::AVG:
        owned.push_back(castTo(in.argument, sumType(argType(agg))));
        add(owned.back()->view(), cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        add(in.argument, cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
        break;
    case AggKind::MIN: add(in.argument, cudf::make_min_aggregation<cudf::groupby_aggregation>()); break;
    case AggKind::MAX: add(in.argument, cudf::make_max_aggregation<cudf::groupby_aggregation>()); break;
    case AggKind::COLLECT:
        add(in.argument, cudf::make_collect_list_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
        break;
    case AggKind::COLLECT_ALL:
        add(in.argument, cudf::make_collect_list_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
        break;
    default: break;
    }
}

size_t stateCount(const Expr& agg) {
    return !usesSet(agg) && kindOf(agg) == AggKind::AVG ? 2 : 1;
}

// Merge aggregation for state column `s` of `agg`.
GroupbyAgg mergeAggregation(const Expr& agg, size_t s) {
    (void)s;
    if (usesSet(agg)) {
        return cudf::make_merge_sets_aggregation<cudf::groupby_aggregation>(
            cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL);
    }
    switch (kindOf(agg)) {
    case AggKind::MIN: return cudf::make_min_aggregation<cudf::groupby_aggregation>();
    case AggKind::MAX: return cudf::make_max_aggregation<cudf::groupby_aggregation>();
    case AggKind::COLLECT:
    case AggKind::COLLECT_ALL: return cudf::make_merge_lists_aggregation<cudf::groupby_aggregation>();
    default: return cudf::make_sum_aggregation<cudf::groupby_aggregation>();
    }
}

std::unique_ptr<cudf::column> zeros(cudf::size_type n) {
    return gpu::zeroColumn(cudf::data_type{cudf::type_id::INT8}, n);
}

// Integer sums are returned as INT64 (except for INT128 arguments, kept as INT128).
bool narrowSum(const LogicalType& t) {
    return t.isInteger() && t.id() != TypeID::INT128 && t.id() != TypeID::UINT128;
}

// DECIMAL128 sums of integers -> INT64, failing beyond the INT64 range.
std::unique_ptr<cudf::column> exactSumToInt64(cudf::column_view sums) {
    auto in = kernels::inColumn<__int128>(sums);
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    auto result = kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, sums.size(),
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            const __int128 v = in[i];
            if (v > INT64_MAX || v < INT64_MIN) {
                err.raise(i);
                return false;
            }
            out = static_cast<int64_t>(v);
            return true;
        });
    if (flag.check()) {
        throw OverflowException("SUM is not within INT64 range.");
    }
    return result;
}

// Lists with no elements become NULL.
std::unique_ptr<cudf::column> emptyListsToNull(std::unique_ptr<cudf::column> lists) {
    auto counts = cudf::lists::count_elements(cudf::lists_column_view(lists->view()), gpu::stream(),
        gpu::memoryResource());
    auto c = kernels::inColumn<int32_t>(counts->view());
    auto [mask, nulls] = kernels::makeValidity(lists->size(),
        [=] __device__(cudf::size_type i) { return c.valid(i) && c[i] > 0; });
    if (nulls > 0) {
        lists->set_null_mask(std::move(mask), nulls, gpu::stream());
        lists = cudf::purge_nonempty_nulls(lists->view(), gpu::stream(), gpu::memoryResource());
    }
    return lists;
}

// Sums over a group: one thread takes this many values at a time.
constexpr cudf::size_type EXACT_PIECE_VALUES = 4096;

// One thread per piece [begins[p], ends[p]) of a large group: its accumulator.
__global__ void exactRangesKernel(const double* values, const cudf::bitmask_type* mask, int64_t maskOffset,
    const int64_t* begins, const int64_t* ends, int64_t pieces, exact_sum::Accumulator* out) {
    const int64_t piece = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (piece >= pieces) {
        return;
    }
    exact_sum::Accumulator sum;
    sum.clear();
    for (int64_t i = begins[piece]; i < ends[piece]; i++) {
        if (!mask || cudf::bit_is_set(mask, static_cast<cudf::size_type>(i + maskOffset))) {
            sum.add(values[i]);
        }
    }
    sum.normalize();
    out[piece] = sum;
}

// One thread per large group: its pieces merged and rounded.
__global__ void exactRoundKernel(const exact_sum::Accumulator* pieces, const int64_t* firstPiece, int64_t groups,
    double* sums, uint8_t* valid) {
    const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= groups) {
        return;
    }
    exact_sum::Accumulator sum;
    sum.clear();
    for (int64_t p = firstPiece[g]; p < firstPiece[g + 1]; p++) {
        sum.merge(pieces[p]);
    }
    valid[g] = sum.valid > 0;
    sums[g] = sum.round();
}

// The correctly rounded sum of each group of contiguous values; NULL for a group without non-NULL values.
// `offsets` has one more entry than there are groups. Each group is one thread with its own accumulator, on the stack;
// a large group is cut into pieces first, each with its own thread, so that few large groups use the whole GPU.
std::unique_ptr<cudf::column> exactGroupSums(cudf::column_view values, const cudf::size_type* offsets,
    cudf::size_type groups) {
    auto v = kernels::inColumn<double>(values);
    const auto policy = rmm::exec_policy(gpu::stream(), gpu::memoryResource());
    rmm::device_uvector<int32_t> large(static_cast<size_t>(groups), gpu::stream(), gpu::memoryResource());
    auto counting = thrust::make_counting_iterator<int32_t>(0);
    const auto largeEnd = thrust::copy_if(policy, counting, counting + groups, large.begin(),
        [offsets] __device__(int32_t g) -> bool { return offsets[g + 1] - offsets[g] > EXACT_PIECE_VALUES; });
    const int32_t numLarge = static_cast<int32_t>(largeEnd - large.begin());
    rmm::device_uvector<double> largeSums(static_cast<size_t>(numLarge), gpu::stream(), gpu::memoryResource());
    rmm::device_uvector<uint8_t> largeValid(static_cast<size_t>(numLarge), gpu::stream(), gpu::memoryResource());
    if (numLarge > 0) {
        // The pieces of the large groups: a table of group sizes, not rows of data.
        std::vector<int32_t> ids(static_cast<size_t>(numLarge));
        GG_CUDA_CHECK(cudaMemcpyAsync(ids.data(), large.data(), ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, gpu::stream().get()));
        std::vector<cudf::size_type> bounds(static_cast<size_t>(groups) + 1);
        GG_CUDA_CHECK(cudaMemcpyAsync(bounds.data(), offsets, bounds.size() * sizeof(cudf::size_type), cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
        std::vector<int64_t> begins, ends, firstPiece{0};
        for (const auto g : ids) {
            for (int64_t at = bounds[static_cast<size_t>(g)]; at < bounds[static_cast<size_t>(g) + 1]; at += EXACT_PIECE_VALUES) {
                begins.push_back(at);
                ends.push_back(std::min<int64_t>(at + EXACT_PIECE_VALUES, bounds[static_cast<size_t>(g) + 1]));
            }
            firstPiece.push_back(static_cast<int64_t>(begins.size()));
        }
        const auto pieces = static_cast<int64_t>(begins.size());
        auto upload = [](const std::vector<int64_t>& from) {
            rmm::device_uvector<int64_t> to(from.size(), gpu::stream(), gpu::memoryResource());
            GG_CUDA_CHECK(cudaMemcpyAsync(to.data(), from.data(), from.size() * sizeof(int64_t), cudaMemcpyHostToDevice, gpu::stream().get()));
            return to;
        };
        auto beginsDevice = upload(begins), endsDevice = upload(ends), firstDevice = upload(firstPiece);
        rmm::device_uvector<exact_sum::Accumulator> parts(static_cast<size_t>(pieces), gpu::stream(), gpu::memoryResource());
        exactRangesKernel<<<static_cast<unsigned>((pieces + 31) / 32), 32, 0, gpu::stream().get()>>>(values.data<double>(),
            values.nullable() && values.null_count() > 0 ? values.null_mask() : nullptr, values.offset(), beginsDevice.data(), endsDevice.data(),
            pieces, parts.data());
        GG_CUDA_CHECK(cudaGetLastError());
        exactRoundKernel<<<static_cast<unsigned>((numLarge + 31) / 32), 32, 0, gpu::stream().get()>>>(parts.data(), firstDevice.data(), numLarge,
            largeSums.data(), largeValid.data());
        GG_CUDA_CHECK(cudaGetLastError());
        gpu::stream().sync(); // the uploads and pieces go when this block ends
    }
    const auto* largeIds = large.data();
    const auto* largeSum = largeSums.data();
    const auto* largeOk = largeValid.data();
    return kernels::map<double>(cudf::data_type{cudf::type_id::FLOAT64}, groups,
        [=] __device__(cudf::size_type g, double& out) {
            const auto begin = offsets[g];
            const auto end = offsets[g + 1];
            if (end - begin > EXACT_PIECE_VALUES) {
                int32_t lo = 0, hi = numLarge - 1;
                while (lo < hi) {
                    const int32_t mid = lo + (hi - lo) / 2;
                    if (largeIds[mid] < g) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                out = largeSum[lo];
                return largeOk[lo] != 0;
            }
            // A single addition is correctly rounded: most groups need no accumulator.
            int seen = 0;
            double first = 0, second = 0;
            cudf::size_type i = begin;
            for (; i < end && seen < 2; i++) {
                if (v.valid(i)) {
                    (seen == 0 ? first : second) = v[i];
                    seen++;
                }
            }
            while (i < end && !v.valid(i)) {
                i++;
            }
            if (i == end) {
                out = seen == 2 ? first + second : first;
                return seen > 0;
            }
            exact_sum::Accumulator sum;
            sum.clear();
            sum.add(first);
            sum.add(second);
            for (; i < end; i++) {
                if (v.valid(i)) {
                    sum.add(v[i]);
                }
            }
            out = sum.round();
            return true;
        });
}

// Pieces of a global sum, one thread each, so that the piece sums need no atomics.
__global__ void exactPiecesKernel(const double* values, const cudf::bitmask_type* mask, int64_t maskOffset,
    int64_t n, int64_t pieces, exact_sum::Accumulator* out) {
    const int64_t piece = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (piece >= pieces) {
        return;
    }
    exact_sum::Accumulator sum;
    sum.clear();
    const int64_t end = n * (piece + 1) / pieces;
    for (int64_t i = n * piece / pieces; i < end; i++) {
        if (!mask || cudf::bit_is_set(mask, static_cast<cudf::size_type>(i + maskOffset))) {
            sum.add(values[i]);
        }
    }
    sum.normalize();
    out[piece] = sum;
}

// One thread per word of the accumulator: the sum of `count` accumulators.
__global__ void exactMergeKernel(const int64_t* in, int64_t count, int64_t* out) {
    const int word = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (word >= exact_sum::STATE_ROWS) {
        return;
    }
    int64_t total = 0;
    for (int64_t p = 0; p < count; p++) {
        total += in[p * exact_sum::STATE_ROWS + word];
    }
    out[word] = total;
}

std::unique_ptr<cudf::column> mergeExactStates(cudf::column_view states) {
    auto out = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64}, exact_sum::STATE_ROWS,
        cudf::mask_state::UNALLOCATED, gpu::stream(), gpu::memoryResource());
    exactMergeKernel<<<(exact_sum::STATE_ROWS + 31) / 32, 32, 0, gpu::stream().get()>>>(states.data<int64_t>(),
        states.size() / exact_sum::STATE_ROWS, out->mutable_view().data<int64_t>());
    GG_CUDA_CHECK(cudaGetLastError());
    return out;
}

// The partial state of a sum over all rows of a chunk, one group: exact_sum::STATE_ROWS rows of INT64.
std::unique_ptr<cudf::column> exactGlobalState(cudf::column_view argument) {
    auto doubles = argument.type().id() == cudf::type_id::FLOAT64 ? nullptr : castTo(argument, cudf::data_type{cudf::type_id::FLOAT64});
    const auto values = doubles ? doubles->view() : argument;
    const int64_t n = values.size();
    // Enough to fill the GPU; a thread's piece is at least a few thousand values.
    const int64_t pieces = std::clamp<int64_t>(n / 4096, 1, 4096);
    rmm::device_uvector<exact_sum::Accumulator> parts(static_cast<size_t>(pieces), gpu::stream(), gpu::memoryResource());
    exactPiecesKernel<<<static_cast<unsigned>((pieces + 31) / 32), 32, 0, gpu::stream().get()>>>(values.data<double>(),
        values.nullable() && values.null_count() > 0 ? values.null_mask() : nullptr, values.offset(), n, pieces, parts.data());
    GG_CUDA_CHECK(cudaGetLastError());
    cudf::column_view words(cudf::data_type{cudf::type_id::INT64}, static_cast<cudf::size_type>(pieces * exact_sum::STATE_ROWS),
        parts.data(), nullptr, 0);
    return mergeExactStates(words);
}

// Whether the state of this aggregate is the exact one of a global sum (a sum's state is otherwise FLOAT64).
bool exactState(const Expr& agg, const std::vector<std::unique_ptr<cudf::column>>& state) {
    return builtin(agg) && floatSum(agg) && !agg.distinct && state.size() == 1 &&
           state[0]->type().id() == cudf::type_id::INT64;
}

// The sum and the number of values of a merged exact state; both NULL-free when there were values.
std::unique_ptr<cudf::column> finalizeExact(const Expr& agg, const std::unique_ptr<cudf::column>& state) {
    const auto f64 = cudf::data_type{cudf::type_id::FLOAT64};
    if (state->size() == 0) {
        return cudf::make_empty_column(f64);
    }
    // The accumulator's words: a constant-size state, not rows of data.
    exact_sum::Accumulator sum;
    GG_CUDA_CHECK(cudaMemcpyAsync(&sum, state->view().data<int64_t>(), sizeof(sum), cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    if (sum.valid == 0) {
        return makeNullColumn(LogicalType(TypeID::DOUBLE), 1);
    }
    double value = sum.round();
    if (kindOf(agg) == AggKind::AVG) {
        value /= static_cast<double>(sum.valid);
    }
    return makeConstantColumn(Value(value), TypeID::DOUBLE, 1);
}

// Sums of each list of a set; lists without elements give NULL.
std::unique_ptr<cudf::column> segmentedReduce(cudf::column_view unsorted,
    std::unique_ptr<cudf::segmented_reduce_aggregation> agg, cudf::data_type outType,
    cudf::data_type childType) {
    if (childType.id() == cudf::type_id::FLOAT64) {
        cudf::lists_column_view l(unsorted);
        auto child = castTo(l.child(), childType);
        return exactGroupSums(child->view(), l.offsets().data<cudf::size_type>() + unsorted.offset(), unsorted.size());
    }
    cudf::lists_column_view l(unsorted);
    auto child = castTo(l.child(), childType);
    auto offsets = l.offsets();
    cudf::device_span<cudf::size_type const> span(offsets.data<cudf::size_type>() + unsorted.offset(),
        static_cast<size_t>(unsorted.size()) + 1);
    return cudf::segmented_reduce(child->view(), span, *agg, outType, cudf::null_policy::EXCLUDE,
        std::nullopt, gpu::stream(), gpu::memoryResource());
}

std::unique_ptr<cudf::column> divide(cudf::column_view sum, cudf::column_view count) {
    auto s = kernels::inColumn<double>(sum);
    auto c = kernels::inColumn<int64_t>(count);
    return kernels::map<double>(cudf::data_type{cudf::type_id::FLOAT64}, sum.size(),
        [=] __device__(cudf::size_type i, double& out) {
            if (!s.valid(i) || !c.valid(i) || c[i] == 0) {
                return false;
            }
            out = s[i] / static_cast<double>(c[i]);
            return true;
        });
}

// AVG of integers and decimals: the exact sum (DECIMAL128) over the count.
std::unique_ptr<cudf::column> divideExact(cudf::column_view sum, cudf::column_view count) {
    auto s = kernels::inColumn<__int128>(sum);
    auto c = kernels::inColumn<int64_t>(count);
    const double divisor = decimalDivisor(sum.type().scale());
    return kernels::map<double>(cudf::data_type{cudf::type_id::FLOAT64}, sum.size(),
        [=] __device__(cudf::size_type i, double& out) {
            if (!s.valid(i) || !c.valid(i) || c[i] == 0) {
                return false;
            }
            out = exactAverage(s[i], static_cast<uint64_t>(c[i])) / divisor;
            return true;
        });
}

std::unique_ptr<cudf::column> averageOf(cudf::column_view sum, cudf::column_view count) {
    return sum.type().id() == cudf::type_id::FLOAT64 ? divide(sum, count) : divideExact(sum, count);
}

std::unique_ptr<cudf::column> finalizeOne(const Expr& agg,
    std::vector<std::unique_ptr<cudf::column>>& state) {
    const auto kind = kindOf(agg);
    const auto& type = argType(agg);
    if (exactState(agg, state)) {
        return finalizeExact(agg, state[0]);
    }
    if (usesSet(agg)) {
        auto& set = state[0];
        switch (kind) {
        case AggKind::COUNT:
            return toInt64(cudf::lists::count_elements(cudf::lists_column_view(set->view()),
                gpu::stream(), gpu::memoryResource())
                               ->view());
        case AggKind::SUM: {
            auto st = sumType(type);
            auto sums = segmentedReduce(set->view(),
                cudf::make_sum_aggregation<cudf::segmented_reduce_aggregation>(), st, st);
            return narrowSum(type) ? exactSumToInt64(sums->view()) : std::move(sums);
        }
        case AggKind::AVG: {
            auto st = sumType(type);
            auto sums = segmentedReduce(set->view(),
                cudf::make_sum_aggregation<cudf::segmented_reduce_aggregation>(), st, st);
            auto counts = toInt64(cudf::lists::count_elements(cudf::lists_column_view(set->view()),
                gpu::stream(), gpu::memoryResource())
                                      ->view());
            return averageOf(sums->view(), counts->view());
        }
        default: return emptyListsToNull(std::move(set));
        }
    }
    switch (kind) {
    case AggKind::COUNT_STAR:
    case AggKind::COUNT: return toInt64(state[0]->view());
    case AggKind::SUM:
        return narrowSum(type) ? exactSumToInt64(state[0]->view()) : std::move(state[0]);
    case AggKind::AVG: return averageOf(state[0]->view(), state[1]->view());
    case AggKind::COLLECT: return emptyListsToNull(std::move(state[0]));
    default: return std::move(state[0]);
    }
}

// Groupby that also accepts zero key columns (one group over all rows).
struct KeyedGroupby {
    std::unique_ptr<cudf::column> dummy;
    cudf::table_view keys;
    bool hasKeys;

    explicit KeyedGroupby(cudf::table_view k, cudf::size_type numRows) : hasKeys(k.num_columns() > 0) {
        if (hasKeys) {
            keys = k;
        } else {
            dummy = zeros(numRows);
            keys = cudf::table_view({dummy->view()});
        }
    }
};

std::vector<const Expr*> aggregatesOf(const std::vector<AggregateInput>& inputs) {
    std::vector<const Expr*> aggs;
    for (const auto& in : inputs) {
        aggs.push_back(in.aggregate);
    }
    return aggs;
}

} // namespace

namespace {

// Whether the aggregate reads its argument (all but COUNT(*)).
bool kindOfOrCustomNeedsArg(const Expr& agg) {
    return !builtin(agg) || kindOf(agg) != AggKind::COUNT_STAR;
}

bool anyCustom(const std::vector<const Expr*>& aggs) {
    for (const auto* a : aggs) {
        if (!builtin(*a)) {
            return true;
        }
    }
    return false;
}

// Group-sorted evaluation: custom aggregates and deterministic floating-point sums need it.
bool needsSorted(const std::vector<const Expr*>& aggs) {
    for (const auto* a : aggs) {
        if (!builtin(*a) || (floatSum(*a) && !a->distinct)) {
            return true;
        }
    }
    return false;
}

// SUM / AVG of FLOAT / DOUBLE over contiguous groups: the exact sum of each group (and count for AVG).
std::vector<std::unique_ptr<cudf::column>> canonicalFloatSum(const Expr& agg,
    cudf::column_view argument, cudf::column_view offsets) {
    auto values = castTo(argument, cudf::data_type{cudf::type_id::FLOAT64});
    cudf::device_span<cudf::size_type const> span(offsets.data<cudf::size_type>(),
        static_cast<size_t>(offsets.size()));
    std::vector<std::unique_ptr<cudf::column>> states;
    states.push_back(exactGroupSums(values->view(), offsets.data<cudf::size_type>(), offsets.size() - 1));
    if (kindOf(agg) == AggKind::AVG) {
        auto valid = cudf::is_valid(argument, gpu::stream(), gpu::memoryResource());
        auto ones = castTo(valid->view(), cudf::data_type{cudf::type_id::INT64});
        auto counts = cudf::segmented_reduce(ones->view(), span,
            *cudf::make_sum_aggregation<cudf::segmented_reduce_aggregation>(),
            cudf::data_type{cudf::type_id::INT64}, cudf::null_policy::EXCLUDE, std::nullopt, gpu::stream(),
            gpu::memoryResource());
        // A group without rows sums to NULL: its count is 0.
        cudf::numeric_scalar<int64_t> zero(0, true, gpu::stream());
        states.push_back(cudf::replace_nulls(counts->view(), zero, gpu::stream(), gpu::memoryResource()));
    }
    return states;
}

std::unique_ptr<cudf::column> offsetsColumn(const std::vector<cudf::size_type>& offsets) {
    auto col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(offsets.size()), cudf::mask_state::UNALLOCATED, gpu::stream(),
        gpu::memoryResource());
    GG_CUDA_CHECK(cudaMemcpyAsync(col->mutable_view().data<int32_t>(), offsets.data(),
        offsets.size() * sizeof(cudf::size_type), cudaMemcpyHostToDevice, gpu::stream().get()));
    gpu::stream().sync();
    return col;
}

// A custom DISTINCT aggregate: its argument with duplicate (keys, argument) rows removed, grouped.
std::vector<std::unique_ptr<cudf::column>> customDistinctPartial(const Expr& agg,
    cudf::table_view keys, cudf::column_view argument) {
    std::vector<cudf::column_view> cols(keys.begin(), keys.end());
    cols.push_back(argument);
    std::vector<cudf::size_type> all(cols.size());
    for (size_t i = 0; i < all.size(); i++) {
        all[i] = static_cast<cudf::size_type>(i);
    }
    auto unique = cudf::distinct(cudf::table_view(cols), all, cudf::duplicate_keep_option::KEEP_ANY,
        cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream(), gpu::memoryResource());
    std::vector<cudf::column_view> keyViews;
    for (cudf::size_type i = 0; i < keys.num_columns(); i++) {
        keyViews.push_back(unique->view().column(i));
    }
    cudf::groupby::groupby gb(cudf::table_view(keyViews), cudf::null_policy::INCLUDE);
    auto groups = gb.get_groups(cudf::table_view({unique->view().column(keys.num_columns())}),
        gpu::stream(), gpu::memoryResource());
    auto offsets = offsetsColumn(groups.offsets);
    return agg.aggregate->impl->partial(agg, groups.values->view().column(0), offsets->view());
}

// Built-in and custom aggregates together: rows sorted by key (get_groups), built-ins through a
// groupby over the sorted keys (same group order), custom ones on the contiguous groups.
PartialAggregates sortedPartial(const KeyedGroupby& g, const std::vector<AggregateInput>& inputs) {
    std::vector<cudf::column_view> args;
    for (const auto& in : inputs) {
        args.push_back(kindOfOrCustomNeedsArg(*in.aggregate) ? in.argument : g.keys.column(0));
    }
    cudf::groupby::groupby gb(g.keys, cudf::null_policy::INCLUDE);
    auto groups = gb.get_groups(cudf::table_view(args), gpu::stream(), gpu::memoryResource());
    auto offsets = offsetsColumn(groups.offsets);
    cudf::groupby::groupby sortedGb(groups.keys->view(), cudf::null_policy::INCLUDE, cudf::sorted::YES);
    std::vector<cudf::groupby::aggregation_request> requests;
    std::vector<std::unique_ptr<cudf::column>> owned;
    for (size_t i = 0; i < inputs.size(); i++) {
        const auto& agg = *inputs[i].aggregate;
        if (builtin(agg) && !(floatSum(agg) && !agg.distinct)) {
            AggregateInput sorted{inputs[i].aggregate, groups.values->view().column(static_cast<int>(i))};
            partialRequest(sorted, groups.keys->view().column(0), requests, owned);
        }
    }
    if (requests.empty()) {
        // Only custom / canonical aggregates: one request so that the group keys come out.
        cudf::groupby::aggregation_request r;
        r.values = groups.keys->view().column(0);
        r.aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
        requests.push_back(std::move(r));
    }
    auto [uniqueKeys, results] = sortedGb.aggregate(requests, gpu::stream(), gpu::memoryResource());
    PartialAggregates out;
    out.keys = g.hasKeys ? std::move(uniqueKeys) : std::make_unique<cudf::table>();
    size_t r = 0;
    for (size_t i = 0; i < inputs.size(); i++) {
        const auto& agg = *inputs[i].aggregate;
        std::vector<std::unique_ptr<cudf::column>> state;
        if (floatSum(agg) && !agg.distinct) {
            state = canonicalFloatSum(agg, groups.values->view().column(static_cast<int>(i)), offsets->view());
        } else if (builtin(agg)) {
            for (size_t k = 0; k < stateCount(agg); k++) {
                auto col = std::move(results[r++].results[0]);
                state.push_back(normalizedState(agg, std::move(col)));
            }
        } else if (agg.distinct) {
            state = customDistinctPartial(agg, g.keys, inputs[i].argument);
        } else {
            state = agg.aggregate->impl->partial(agg, groups.values->view().column(static_cast<int>(i)),
                offsets->view());
        }
        out.states.push_back(std::move(state));
    }
    return out;
}

// The states of COUNT aggregates over rows that all have one key: known from the sizes and null
// counts, or one sum of the weights. Nullopt when an aggregate needs real work.
std::optional<PartialAggregates> constantKeyCounts(cudf::table_view keys, const std::vector<AggregateInput>& inputs,
    cudf::size_type numRows) {
    for (const auto& in : inputs) {
        const bool weighted = in.weights.type().id() == cudf::type_id::INT64;
        if (!builtin(*in.aggregate) || in.aggregate->distinct || (weighted && in.weights.null_count() != 0)) {
            return std::nullopt;
        }
        const auto kind = kindOf(*in.aggregate);
        // A weighted COUNT would have to skip the weights of its NULL rows.
        if (kind != AggKind::COUNT_STAR && !(kind == AggKind::COUNT && (!weighted || in.argument.null_count() == 0))) {
            return std::nullopt;
        }
    }
    std::optional<int64_t> weightSum;
    PartialAggregates out;
    std::vector<std::unique_ptr<cudf::column>> keyColumns;
    for (const auto& k : keys) {
        keyColumns.push_back(gpu::zeroColumn(k.type(), 1));
    }
    out.keys = std::make_unique<cudf::table>(std::move(keyColumns));
    for (const auto& in : inputs) {
        int64_t count;
        if (in.weights.type().id() == cudf::type_id::INT64) {
            if (!weightSum) {
                weightSum = checkedWeightSum(in.weights);
            }
            count = *weightSum;
        } else {
            count = kindOf(*in.aggregate) == AggKind::COUNT_STAR ? numRows : numRows - in.argument.null_count();
        }
        std::vector<std::unique_ptr<cudf::column>> state;
        state.push_back(makeConstantColumn(Value(count), TypeID::INT64, 1));
        out.states.push_back(std::move(state));
    }
    return out;
}

} // namespace

PartialAggregates partialAggregate(cudf::table_view keys, const std::vector<AggregateInput>& inputs, bool keysConstant) {
    cudf::size_type numRows = keys.num_columns() ? keys.num_rows() : 0;
    for (const auto& in : inputs) {
        if (!builtin(*in.aggregate) || kindOf(*in.aggregate) != AggKind::COUNT_STAR) {
            numRows = in.argument.size();
        }
    }
    if (keysConstant && numRows > 0) {
        // A sum over all rows: an exact state of its own, which needs no sort and merges without the rows.
        std::vector<AggregateInput> others;
        std::vector<int> otherAt(inputs.size(), -1);
        for (size_t i = 0; i < inputs.size(); i++) {
            const auto& agg = *inputs[i].aggregate;
            if (!(builtin(agg) && floatSum(agg) && !agg.distinct)) {
                otherAt[i] = static_cast<int>(others.size());
                others.push_back(inputs[i]);
            }
        }
        if (others.size() < inputs.size()) {
            PartialAggregates rest;
            if (others.empty()) {
                std::vector<std::unique_ptr<cudf::column>> keyColumns;
                for (const auto& k : keys) {
                    keyColumns.push_back(gpu::zeroColumn(k.type(), 1));
                }
                rest.keys = std::make_unique<cudf::table>(std::move(keyColumns));
            } else {
                rest = partialAggregate(keys, others, true);
            }
            PartialAggregates out;
            out.keys = std::move(rest.keys);
            for (size_t i = 0; i < inputs.size(); i++) {
                if (otherAt[i] >= 0) {
                    out.states.push_back(std::move(rest.states[static_cast<size_t>(otherAt[i])]));
                } else {
                    std::vector<std::unique_ptr<cudf::column>> state;
                    state.push_back(exactGlobalState(inputs[i].argument));
                    out.states.push_back(std::move(state));
                }
            }
            return out;
        }
        if (auto counts = constantKeyCounts(keys, inputs, numRows)) {
            return std::move(*counts);
        }
    }
    KeyedGroupby g(keys, numRows);
    if (needsSorted(aggregatesOf(inputs))) {
        return sortedPartial(g, inputs);
    }
    std::vector<cudf::groupby::aggregation_request> requests;
    std::vector<std::unique_ptr<cudf::column>> owned;
    for (const auto& in : inputs) {
        partialRequest(in, g.keys.column(0), requests, owned);
    }
    // OP-12: rows already in key order (a scan by key, say) need no hash table: runs are the groups.
    // Checking costs one pass, far less than building the table.
    bool keysSorted = g.hasKeys && numRows > 1;
    for (const auto& k : g.keys) {
        keysSorted = keysSorted && !cudf::is_nested(k.type());
    }
    std::vector<cudf::order> ascending(static_cast<size_t>(g.keys.num_columns()), cudf::order::ASCENDING);
    std::vector<cudf::null_order> nullsLast(static_cast<size_t>(g.keys.num_columns()), cudf::null_order::AFTER);
    keysSorted = keysSorted && cudf::is_sorted(g.keys, ascending, nullsLast, gpu::stream());
    cudf::groupby::groupby gb(g.keys, cudf::null_policy::INCLUDE, keysSorted ? cudf::sorted::YES : cudf::sorted::NO,
        ascending, nullsLast);
    auto [uniqueKeys, results] = gb.aggregate(requests, gpu::stream(), gpu::memoryResource());
    PartialAggregates out;
    out.keys = g.hasKeys ? std::move(uniqueKeys) : std::make_unique<cudf::table>();
    size_t r = 0;
    for (const auto& in : inputs) {
        std::vector<std::unique_ptr<cudf::column>> state;
        for (size_t s = 0; s < stateCount(*in.aggregate); s++) {
            auto col = std::move(results[r++].results[0]);
            state.push_back(normalizedState(*in.aggregate, std::move(col)));
        }
        out.states.push_back(std::move(state));
    }
    return out;
}

PartialAggregates concatenatePartials(const std::vector<const PartialAggregates*>& parts) {
    PartialAggregates out;
    if (parts.empty()) {
        return out;
    }
    std::vector<cudf::table_view> keyViews;
    for (const auto* p : parts) {
        keyViews.push_back(p->keys->view());
    }
    out.keys = parts[0]->keys->num_columns()
                   ? cudf::concatenate(keyViews, gpu::stream(), gpu::memoryResource())
                   : std::make_unique<cudf::table>();
    for (size_t a = 0; a < parts[0]->states.size(); a++) {
        std::vector<std::unique_ptr<cudf::column>> state;
        for (size_t s = 0; s < parts[0]->states[a].size(); s++) {
            std::vector<cudf::column_view> views;
            for (const auto* p : parts) {
                views.push_back(p->states[a][s]->view());
            }
            state.push_back(cudf::concatenate(views, gpu::stream(), gpu::memoryResource()));
        }
        out.states.push_back(std::move(state));
    }
    return out;
}

PartialAggregates mergePartials(const PartialAggregates& partial,
    const std::vector<const Expr*>& aggregates) {
    auto numRows = partial.keys->num_rows();
    if (partial.keys->num_columns() == 0 && !partial.states.empty()) {
        numRows = partial.states[0][0]->size();
    }
    KeyedGroupby g(partial.keys->view(), numRows);
    const bool custom = anyCustom(aggregates);
    // With custom aggregates: sort the states by key first so that groups are contiguous.
    std::unique_ptr<cudf::table> sortedKeys, sortedStates;
    std::unique_ptr<cudf::column> offsets;
    std::vector<cudf::column_view> stateViews; // an exact state merges by itself, without keys
    for (size_t a = 0; a < aggregates.size(); a++) {
        if (exactState(*aggregates[a], partial.states[a])) {
            continue;
        }
        for (const auto& c : partial.states[a]) {
            stateViews.push_back(c->view());
        }
    }
    cudf::table_view keysView = g.keys;
    if (custom) {
        cudf::groupby::groupby byKey(g.keys, cudf::null_policy::INCLUDE);
        auto groups = byKey.get_groups(cudf::table_view(stateViews), gpu::stream(), gpu::memoryResource());
        sortedKeys = std::move(groups.keys);
        sortedStates = std::move(groups.values);
        offsets = offsetsColumn(groups.offsets);
        keysView = sortedKeys->view();
        for (size_t i = 0; i < stateViews.size(); i++) {
            stateViews[i] = sortedStates->view().column(static_cast<int>(i));
        }
    }
    std::vector<cudf::groupby::aggregation_request> requests;
    std::vector<std::unique_ptr<cudf::column>> owned;
    size_t v = 0;
    for (size_t a = 0; a < aggregates.size(); a++) {
        if (exactState(*aggregates[a], partial.states[a])) {
            continue;
        }
        const auto kind = builtin(*aggregates[a]) ? kindOf(*aggregates[a]) : AggKind::COLLECT;
        const bool count = (kind == AggKind::COUNT || kind == AggKind::COUNT_STAR) && !usesSet(*aggregates[a]);
        for (size_t s = 0; s < partial.states[a].size(); s++, v++) {
            if (!builtin(*aggregates[a])) {
                continue;
            }
            cudf::groupby::aggregation_request r;
            // KERN-A1: partial counts of several chunks may together pass INT64.
            r.values = count ? countSumValues(stateViews[v], owned) : stateViews[v];
            r.aggregations.push_back(mergeAggregation(*aggregates[a], s));
            requests.push_back(std::move(r));
        }
    }
    if (requests.empty()) {
        cudf::groupby::aggregation_request r;
        r.values = keysView.column(0);
        r.aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
        requests.push_back(std::move(r));
    }
    cudf::groupby::groupby gb(keysView, cudf::null_policy::INCLUDE,
        custom ? cudf::sorted::YES : cudf::sorted::NO);
    auto [uniqueKeys, results] = gb.aggregate(requests, gpu::stream(), gpu::memoryResource());
    PartialAggregates out;
    out.keys = g.hasKeys ? std::move(uniqueKeys) : std::make_unique<cudf::table>();
    size_t r = 0;
    v = 0;
    for (size_t a = 0; a < aggregates.size(); a++) {
        std::vector<std::unique_ptr<cudf::column>> state;
        if (exactState(*aggregates[a], partial.states[a])) {
            state.push_back(mergeExactStates(partial.states[a][0]->view()));
        } else if (builtin(*aggregates[a])) {
            for (size_t s = 0; s < partial.states[a].size(); s++, v++) {
                state.push_back(normalizedState(*aggregates[a], std::move(results[r++].results[0])));
            }
        } else {
            std::vector<cudf::column_view> mine(stateViews.begin() + static_cast<long>(v),
                stateViews.begin() + static_cast<long>(v + partial.states[a].size()));
            v += partial.states[a].size();
            state = aggregates[a]->aggregate->impl->merge(*aggregates[a], mine, offsets->view());
        }
        out.states.push_back(std::move(state));
    }
    return out;
}

GroupedAggregates finalizeAggregates(PartialAggregates partial,
    const std::vector<const Expr*>& aggregates) {
    GroupedAggregates out;
    out.keys = std::move(partial.keys);
    for (size_t a = 0; a < aggregates.size(); a++) {
        const auto& agg = *aggregates[a];
        out.values.push_back(builtin(agg) ? finalizeOne(agg, partial.states[a])
                                          : agg.aggregate->impl->finalize(agg, std::move(partial.states[a])));
    }
    return out;
}

GroupedAggregates groupByAggregate(cudf::table_view keys, const std::vector<AggregateInput>& inputs) {
    return finalizeAggregates(partialAggregate(keys, inputs), aggregatesOf(inputs));
}

std::vector<std::unique_ptr<cudf::column>> reduceAggregates(const std::vector<AggregateInput>& inputs,
    cudf::size_type numRows) {
    std::vector<std::unique_ptr<cudf::column>> out;
    if (numRows == 0) {
        for (const auto& in : inputs) {
            const auto& agg = *in.aggregate;
            const auto& type = agg.type;
            if (!builtin(agg)) {
                // One empty group.
                auto offsets = offsetsColumn({0, 0});
                auto empty = makeNullColumn(agg.children.at(0)->type, 0);
                out.push_back(agg.aggregate->impl->finalize(agg,
                    agg.aggregate->impl->partial(agg, empty->view(), offsets->view())));
                continue;
            }
            const auto kind = kindOf(agg);
            out.push_back(kind == AggKind::COUNT || kind == AggKind::COUNT_STAR
                              ? makeConstantColumn(Value(int64_t{0}), type, 1)
                              : makeNullColumn(type, 1));
        }
        return out;
    }
    auto dummy = zeros(numRows);
    auto grouped = groupByAggregate(cudf::table_view({dummy->view()}), inputs);
    return std::move(grouped.values);
}

// ---------------------------------------------------------------------------------------------

void registerAggregateFunctions(FunctionRegistry& r) {
    auto add = [&](std::string name, std::vector<TypeID> params, TypeID result, AggKind kind,
                   std::function<LogicalType(const std::vector<LogicalType>&)> bind = nullptr) {
        AggregateFunction f;
        f.name = std::move(name);
        f.params = std::move(params);
        f.result = result;
        f.bindResult = std::move(bind);
        f.impl = std::make_shared<BuiltinAggregate>(kind);
        r.addAggregate(std::move(f));
    };
    auto sameType = [](const std::vector<LogicalType>& t) { return t[0]; };
    add("COUNT_STAR", {}, TypeID::INT64, AggKind::COUNT_STAR);
    add("COUNT", {TypeID::ANY}, TypeID::INT64, AggKind::COUNT);
    add("SUM", {TypeID::INT64}, TypeID::INT64, AggKind::SUM);
    add("SUM", {TypeID::INT128}, TypeID::INT128, AggKind::SUM);
    add("SUM", {TypeID::DOUBLE}, TypeID::DOUBLE, AggKind::SUM);
    add("SUM", {TypeID::DECIMAL}, TypeID::DECIMAL, AggKind::SUM,
        [](const std::vector<LogicalType>& t) { return LogicalType::decimal(38, t[0].scale()); });
    add("AVG", {TypeID::DOUBLE}, TypeID::DOUBLE, AggKind::AVG);
    // Exact sums, like SUM; the result is a DOUBLE. INT128 and UINT128 go through DOUBLE: their sums
    // can leave the 128 bits of the accumulator.
    add("AVG", {TypeID::INT64}, TypeID::DOUBLE, AggKind::AVG);
    add("AVG", {TypeID::UINT64}, TypeID::DOUBLE, AggKind::AVG);
    add("AVG", {TypeID::DECIMAL}, TypeID::DOUBLE, AggKind::AVG);
    // Nodes and relationships have no order to take a minimum in.
    auto orderedType = [](const std::vector<LogicalType>& t) {
        if (t[0].id() == TypeID::NODE || t[0].id() == TypeID::REL) {
            throw BinderException("MIN and MAX do not take " + t[0].toString() + ".");
        }
        return t[0];
    };
    add("MIN", {TypeID::ANY}, TypeID::ANY, AggKind::MIN, orderedType);
    add("MAX", {TypeID::ANY}, TypeID::ANY, AggKind::MAX, orderedType);
    add("COLLECT", {TypeID::ANY}, TypeID::ANY, AggKind::COLLECT,
        [](const std::vector<LogicalType>& t) { return LogicalType::list(t[0]); });
    // COLLECT { ... } (RL-02): the rows as they are, NULLs too. The planner's; not for queries.
    add("__COLLECT_ALL", {TypeID::ANY}, TypeID::ANY, AggKind::COLLECT_ALL,
        [](const std::vector<LogicalType>& t) { return LogicalType::list(t[0]); });
}

} // namespace creekdb
