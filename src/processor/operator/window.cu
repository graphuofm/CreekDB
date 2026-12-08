// RL-04..RL-07: window functions on the GPU. See window.h for the operator, SPEC_DECISIONS W1..W6
// for the choices. Everything here runs on sorted rows, as device kernels over row positions:
//   - consecutive rows with equal partition keys, and with equal partition + order keys (peers),
//     become runs: a run id per row and the first row of each run;
//   - a frame is two INT32 columns [s, e) of row positions;
//   - COUNT and exact sums are differences of prefix sums. Float sums and MIN / MAX cannot subtract,
//     so they fold two Fenwick arrays relative to the start of the partition (frameFold): the bits
//     of a float sum depend only on the partition's own rows, not on where they sit in the table.
#include "processor/operator/window.h"
#include "processor/operator/window_runs.h"

#include "expression/detail/exact_average.cuh"

#include <algorithm>
#include <cmath>
#include <limits>

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/equality.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <rmm/device_scalar.hpp>
#include <thrust/scan.h>

#include "common/fast_column.h"
#include "common/gpu.h"
#include "expression/aggregate.h"
#include "expression/detail/kernels.cuh"
#include "expression/function_registry.h"
#include "creekdb/exception.h"

namespace creekdb::processor {

namespace {

using cudf::size_type;
template <typename T>
using DeviceVector = rmm::device_uvector<T>;
using Wide = __int128;
using UWide = unsigned __int128;

const cudf::data_type I32{cudf::type_id::INT32};
const cudf::data_type I64{cudf::type_id::INT64};
const cudf::data_type F64{cudf::type_id::FLOAT64};
const cudf::data_type B8{cudf::type_id::BOOL8};

auto policy() {
    return rmm::exec_policy(gpu::stream(), gpu::memoryResource());
}

template <typename T>
DeviceVector<T> deviceVector(size_t n) {
    return DeviceVector<T>(n, gpu::stream(), gpu::memoryResource());
}

// The first row in [lo, hi) with pred(row), if any.
template <typename Pred>
std::optional<int64_t> firstRow(size_type lo, size_type hi, Pred pred) {
    kernels::ErrorFlag flag;
    auto found = flag.ref();
    kernels::forEach(hi - lo, [=] __device__(int64_t k) {
        const auto i = static_cast<size_type>(lo + k);
        if (pred(i)) {
            found.raise(i);
        }
    });
    const auto error = flag.check();
    return error ? std::optional<int64_t>(error->row) : std::nullopt;
}

// What lies outside the rows at hand, when they are a part of a window partition (spill). All zero
// otherwise.
struct SpanContext {
    int64_t headRows = 0;     // rows of the first row's partition before these rows
    int64_t tailRows = 0;     // rows of the last row's partition after these rows
    int64_t headPeerRows = 0; // the same for the first row's peer group
    int64_t tailPeerRows = 0;
    int64_t headDense = 0;    // peer groups of the first partition that ended before these rows
    size_type emitLo = 0;     // results are read from these rows only
    size_type emitHi = 0;
};

// Positions of a row in its partition and peer group, for kernels.
struct Positions {
    const int32_t* partId;
    const int32_t* partStarts;
    const int32_t* peerId;
    const int32_t* peerStarts;
    int32_t lastPart;
    int32_t lastPeer;
    int64_t head, tail, headPeer, tailPeer, headDense;

    __device__ int32_t ps(size_type i) const { return partStarts[partId[i]]; }
    __device__ int32_t pe(size_type i) const { return partStarts[partId[i] + 1]; }
    __device__ int32_t peerStart(size_type i) const { return peerStarts[peerId[i]]; }
    __device__ int32_t peerEnd(size_type i) const { return peerStarts[peerId[i] + 1]; }
    __device__ int64_t before(size_type i) const { return partId[i] == 0 ? head : 0; }
    __device__ int64_t after(size_type i) const { return partId[i] == lastPart ? tail : 0; }
    // Rows of the partition, this row's position in it, and that of its first and past its last peer.
    __device__ int64_t size(size_type i) const { return pe(i) - ps(i) + before(i) + after(i); }
    __device__ int64_t index(size_type i) const { return i - ps(i) + before(i); }
    __device__ int64_t peerIndex(size_type i) const {
        return peerStart(i) - ps(i) + before(i) - (peerId[i] == 0 ? headPeer : 0);
    }
    __device__ int64_t peerLimit(size_type i) const {
        return peerEnd(i) - ps(i) + before(i) + (peerId[i] == lastPeer ? tailPeer : 0);
    }
    __device__ int64_t dense(size_type i) const {
        return peerId[i] - peerId[ps(i)] + (partId[i] == 0 ? headDense : 0);
    }
};

// ---- folds over frames ------------------------------------------------------------------------

struct SumOp {
    using T = double;
    static __host__ __device__ double identity() { return 0.0; }
    static __device__ double apply(double a, double b) { return a + b; }
};
struct MinOp {
    using T = int32_t;
    static __host__ __device__ int32_t identity() { return std::numeric_limits<int32_t>::max(); }
    static __device__ int32_t apply(int32_t a, int32_t b) { return a < b ? a : b; }
};
struct MaxOp {
    using T = int32_t;
    static __host__ __device__ int32_t identity() { return 0; }
    static __device__ int32_t apply(int32_t a, int32_t b) { return a > b ? a : b; }
};

__device__ inline int32_t lowbit(int32_t x) {
    return x & -x;
}

// For every row, Op over its frame [s, e). `up` and `down` are Fenwick arrays indexed by the position
// x = 1, 2, ... of a row in its partition: up[x] folds (x - lowbit(x), x], down[x] folds
// [x, x + lowbit(x)). Any frame is a walk of O(log width) of those. Each is built in place, one level
// per power of two up to the widest frame, so a sliding frame of 7 rows costs 3 levels.
template <typename Op>
DeviceVector<typename Op::T> frameFold(const typename Op::T* values, const int32_t* s, const int32_t* e,
    const int32_t* partId, const int32_t* partStarts, size_type n) {
    using T = typename Op::T;
    auto out = deviceVector<T>(static_cast<size_t>(n));
    auto up = deviceVector<T>(static_cast<size_t>(n));
    auto down = deviceVector<T>(static_cast<size_t>(n));
    auto* f = up.data();
    auto* b = down.data();
    auto* result = out.data();
    kernels::forEach(n, [=] __device__(int64_t i) {
        f[i] = values[i];
        b[i] = values[i];
    });
    const int32_t nothing = 0;
    rmm::device_scalar<int32_t> widestFrame(nothing, gpu::stream(), gpu::memoryResource());
    auto* widestSlot = widestFrame.data();
    kernels::forEach(n, [=] __device__(int64_t i) {
        if (e[i] > s[i]) {
            atomicMax(widestSlot, e[i] - s[i]);
        }
    });
    const int32_t widest = widestFrame.value(gpu::stream());
    for (int32_t half = 1; half * 2 > 0 && half * 2 <= widest; half *= 2) {
        const int32_t size = half * 2;
        kernels::forEach(n, [=] __device__(int64_t row) {
            const auto i = static_cast<int32_t>(row);
            const int32_t begin = partStarts[partId[i]];
            const int32_t x = i - begin + 1;
            if ((x & (size - 1)) != 0) {
                return;
            }
            // up[x - half] and down[x + half] are complete: their lowbit is half.
            f[i] = Op::apply(f[i - half], f[i]);
            if (i + half < partStarts[partId[i] + 1]) {
                b[i] = Op::apply(b[i], b[i + half]);
            }
        });
    }
    kernels::forEach(n, [=] __device__(int64_t row) {
        const auto r = static_cast<int32_t>(row);
        const int32_t begin = partStarts[partId[r]];
        int32_t left = s[r] - begin + 1;
        int32_t right = e[r] - begin;
        T acc = Op::identity();
        while (left <= right && left + lowbit(left) - 1 <= right) {
            acc = Op::apply(acc, b[begin + left - 1]);
            left += lowbit(left);
        }
        T tail = Op::identity();
        while (right >= left && right - lowbit(right) >= left - 1) {
            tail = Op::apply(f[begin + right - 1], tail);
            right -= lowbit(right);
        }
        if (left <= right) {
            acc = Op::apply(acc, values[begin + left - 1]);
        }
        result[r] = Op::apply(acc, tail);
    });
    return out;
}

// ---- frames -----------------------------------------------------------------------------------

constexpr int ERROR_NEGATIVE = 1;
constexpr int ERROR_NULL = 2;
constexpr int ERROR_BUCKETS = 3;
constexpr int ERROR_NTH = 4;

[[noreturn]] void throwFrameError(int code) {
    switch (code) {
    case ERROR_NEGATIVE: throw RuntimeException("A window frame offset must not be negative.");
    case ERROR_NULL: throw RuntimeException("A window frame offset must not be NULL.");
    case ERROR_BUCKETS: throw RuntimeException("The number of NTILE buckets must be positive.");
    default: throw RuntimeException("The position of NTH_VALUE must be positive.");
    }
}

kernels::In<int64_t> countOf(const WindowCount& c, const std::function<cudf::column_view(const std::string&)>& columnNamed) {
    return c.column.empty() ? kernels::inConstant<int64_t>(true, c.constant) : kernels::inColumn<int64_t>(columnNamed(c.column));
}

struct Frame {
    DeviceVector<int32_t> s, e;
};

template <typename W>
__device__ inline bool lessThan(W a, W b) {
    if constexpr (std::is_floating_point_v<W>) {
        // As the sort: NaN is above every other number, and equal to itself.
        const bool an = a != a, bn = b != b;
        return an ? false : bn ? true : a < b;
    } else {
        return a < b;
    }
}

template <typename W>
__device__ inline W addSaturating(W a, W b) {
    if constexpr (std::is_floating_point_v<W>) {
        return a + b;
    } else {
        constexpr W top = static_cast<W>((static_cast<UWide>(1) << 126) - 1 + (static_cast<UWide>(1) << 126));
        if (b > 0 && a > top - b) {
            return top;
        }
        if (b < 0 && a < -top - 1 - b) {
            return -top - 1;
        }
        return a + b;
    }
}

// A fixed-width column for kernels. Not kernels::In, whose constant is a 128-bit member: two of those
// in a closure keep nvcc's front end busy for many minutes. For the same reason a 128-bit constant
// travels in two halves (Halves).
template <typename K>
struct ColumnOf {
    const K* data;
    const cudf::bitmask_type* mask;
    size_type offset;
    explicit ColumnOf(cudf::column_view v)
        : data(v.data<K>()), mask(v.nullable() && v.null_count() > 0 ? v.null_mask() : nullptr), offset(v.offset()) {}
    __device__ bool valid(size_type i) const { return mask == nullptr || cudf::bit_is_set(mask, offset + i); }
    __device__ K operator[](size_type i) const { return data[i]; }
};

struct Halves {
    uint64_t low;
    int64_t high;
    explicit Halves(Wide v) : low(static_cast<uint64_t>(v)), high(static_cast<int64_t>(v >> 64)) {}
    __device__ Wide value() const { return (static_cast<Wide>(high) << 64) | low; }
};

// One side of a RANGE frame with an offset: the first row (in the partition's order) that is not
// before the bound (start), or that is after it (end). A row whose key is NULL has its peers there.
template <typename K, typename W>
void rangeSide(int32_t* out, cudf::column_view keyColumn, cudf::column_view offsetColumn, bool valuesGiven, bool isStart,
    bool preceding, bool ascending, bool nullsFirst, Positions pos, size_type n, kernels::ErrorRef err) {
    const ColumnOf<K> key(keyColumn);
    const ColumnOf<K> offset(offsetColumn);
    const bool subtract = preceding == ascending;
    kernels::forEach(n, [=] __device__(int64_t row) {
        const auto i = static_cast<size_type>(row);
        if (!key.valid(i)) {
            out[i] = isStart ? pos.peerStart(i) : pos.peerEnd(i);
            return;
        }
        const W k = static_cast<W>(key[i]);
        if (!offset.valid(i)) {
            err.raise(row, ERROR_NULL);
            out[i] = i;
            return;
        }
        W bound;
        if (valuesGiven) {
            bound = static_cast<W>(offset[i]);
            if (subtract ? lessThan<W>(k, bound) : lessThan<W>(bound, k)) {
                err.raise(row, ERROR_NEGATIVE);
            }
        } else {
            const W d = static_cast<W>(offset[i]);
            if (d < W{0} || d != d) {
                err.raise(row, ERROR_NEGATIVE);
            }
            bound = addSaturating<W>(k, subtract ? static_cast<W>(-d) : d);
        }
        int32_t lo = pos.ps(i), hi = pos.pe(i);
        while (lo < hi) {
            const int32_t mid = lo + (hi - lo) / 2;
            const bool valid = key.valid(mid);
            const W x = valid ? static_cast<W>(key[mid]) : W{};
            // A frame with an offset holds no NULL keys, wherever the sort put them.
            bool before = nullsFirst;
            if (valid && ascending) {
                before = isStart ? lessThan<W>(x, bound) : !lessThan<W>(bound, x);
            } else if (valid) {
                before = isStart ? lessThan<W>(bound, x) : !lessThan<W>(x, bound);
            }
            if (before) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        out[i] = lo;
    });
}

void rangeSideDispatch(int32_t* out, cudf::column_view key, cudf::column_view offset, bool valuesGiven, bool isStart,
    bool preceding, bool ascending, bool nullsFirst, Positions pos, size_type n, kernels::ErrorRef err) {
    const auto dispatch = [&]<typename K, typename W>() {
        rangeSide<K, W>(out, key, offset, valuesGiven, isStart, preceding, ascending, nullsFirst, pos, n, err);
    };
    using cudf::type_id;
    switch (key.type().id()) {
    case type_id::INT8: dispatch.template operator()<int8_t, Wide>(); break;
    case type_id::INT16: dispatch.template operator()<int16_t, Wide>(); break;
    case type_id::INT32:
    case type_id::DECIMAL32: dispatch.template operator()<int32_t, Wide>(); break;
    case type_id::INT64:
    case type_id::DECIMAL64:
    case type_id::TIMESTAMP_SECONDS:
    case type_id::TIMESTAMP_MILLISECONDS:
    case type_id::TIMESTAMP_MICROSECONDS:
    case type_id::TIMESTAMP_NANOSECONDS: dispatch.template operator()<int64_t, Wide>(); break;
    case type_id::UINT8: dispatch.template operator()<uint8_t, Wide>(); break;
    case type_id::UINT16: dispatch.template operator()<uint16_t, Wide>(); break;
    case type_id::UINT32: dispatch.template operator()<uint32_t, Wide>(); break;
    case type_id::UINT64: dispatch.template operator()<uint64_t, Wide>(); break;
    case type_id::DECIMAL128: dispatch.template operator()<Wide, Wide>(); break;
    case type_id::FLOAT32: dispatch.template operator()<float, double>(); break;
    case type_id::FLOAT64: dispatch.template operator()<double, double>(); break;
    default: throw InternalException("RANGE frame over an unsupported key column");
    }
}

// One side of a ROWS frame.
void rowsSide(int32_t* out, FrameBoundKind kind, kernels::In<int64_t> count, bool isStart, Positions pos, size_type n,
    kernels::ErrorRef err) {
    kernels::forEach(n, [=] __device__(int64_t row) {
        const auto i = static_cast<size_type>(row);
        const int64_t ps = pos.ps(i), pe = pos.pe(i);
        int64_t x = row;
        switch (kind) {
        case FrameBoundKind::UNBOUNDED_PRECEDING: x = ps; break;
        case FrameBoundKind::UNBOUNDED_FOLLOWING: x = pe; break;
        case FrameBoundKind::CURRENT_ROW: x = isStart ? row : row + 1; break;
        default: {
            if (!count.valid(i)) {
                err.raise(row, ERROR_NULL);
                break;
            }
            int64_t d = count[i];
            if (d < 0) {
                err.raise(row, ERROR_NEGATIVE);
                d = 0;
            }
            d = d > INT32_MAX ? INT32_MAX : d;
            x = kind == FrameBoundKind::PRECEDING ? row - d : row + d;
            x += isStart ? 0 : 1;
        }
        }
        x = x < ps ? ps : x;
        x = x > pe ? pe : x;
        out[i] = static_cast<int32_t>(x);
    });
}

// One side of a GROUPS frame with an offset: the group that many groups away, inside the partition.
void groupsSide(int32_t* out, FrameBoundKind kind, kernels::In<int64_t> count, bool isStart, Positions pos, size_type n,
    kernels::ErrorRef err) {
    kernels::forEach(n, [=] __device__(int64_t row) {
        const auto i = static_cast<size_type>(row);
        if (!count.valid(i)) {
            err.raise(row, ERROR_NULL);
            out[i] = i;
            return;
        }
        int64_t d = count[i];
        if (d < 0) {
            err.raise(row, ERROR_NEGATIVE);
            d = 0;
        }
        d = d > INT32_MAX ? INT32_MAX : d;
        const int64_t target = kind == FrameBoundKind::PRECEDING ? int64_t{pos.peerId[i]} - d : int64_t{pos.peerId[i]} + d;
        const int64_t first = pos.peerId[pos.ps(i)], last = pos.peerId[pos.pe(i) - 1];
        if (isStart) {
            out[i] = target > last ? pos.pe(i) : pos.peerStarts[target < first ? first : target];
        } else {
            out[i] = target < first ? pos.ps(i) : pos.peerStarts[(target > last ? last : target) + 1];
        }
    });
}

// Where the frame's unbounded sides and peers reach past the rows at hand (spill).
struct SeedFlags {
    const int32_t* partId;
    const int32_t* peerId;
    int32_t lastPart, lastPeer;
    int64_t headCount = 0, tailCount = 0;
    bool headByPeer = false, tailByPeer = false;
    __device__ bool head(size_type i) const {
        return headCount > 0 && (headByPeer ? peerId[i] == 0 : partId[i] == 0);
    }
    __device__ bool tail(size_type i) const {
        return tailCount > 0 && (tailByPeer ? peerId[i] == lastPeer : partId[i] == lastPart);
    }
};

// One function's aggregate over rows outside the slab.
struct AggSeed {
    int64_t count = 0;
    Wide exact = 0;
    double real = 0;
    std::unique_ptr<cudf::column> value; // MIN, MAX: 1 row
};

// The spilled rows around a slab, for what its frames reach past it.
class SeedSource {
public:
    virtual ~SeedSource() = default;
    // Over the rows [lo, hi), relative to the first row of the slab.
    virtual AggSeed aggregate(const WindowFunctionSpec& spec, int64_t lo, int64_t hi) = 0;
    virtual std::unique_ptr<cudf::column> valueAt(const std::string& column, int64_t position) = 0;
};

std::string aggregateName(const WindowFunctionSpec& spec) {
    return spec.aggregate->aggregate->name;
}

bool isWholePartition(const WindowFunctionSpec& spec) {
    return spec.start.kind == FrameBoundKind::UNBOUNDED_PRECEDING && spec.end.kind == FrameBoundKind::UNBOUNDED_FOLLOWING;
}

template <typename K>
void fillExactPrefix(UWide* prefix, cudf::column_view values) {
    const ColumnOf<K> in(values);
    kernels::forEach(values.size() + int64_t{1}, [=] __device__(int64_t i) {
        if (i == 0) {
            prefix[0] = 0;
            return;
        }
        const auto r = static_cast<size_type>(i - 1);
        prefix[i] = in.valid(r) ? static_cast<UWide>(static_cast<Wide>(in[r])) : UWide{0};
    });
}

// Running sum of the values as 128-bit integers. Differences stay exact: they wrap together.
DeviceVector<UWide> exactPrefix(cudf::column_view values) {
    auto prefix = deviceVector<UWide>(static_cast<size_t>(values.size()) + 1);
    using cudf::type_id;
    switch (values.type().id()) {
    case type_id::INT64:
    case type_id::DECIMAL64: fillExactPrefix<int64_t>(prefix.data(), values); break;
    case type_id::DECIMAL32: fillExactPrefix<int32_t>(prefix.data(), values); break;
    case type_id::DECIMAL128: fillExactPrefix<Wide>(prefix.data(), values); break;
    default: throw InternalException("exact window sum over an unsupported column");
    }
    thrust::inclusive_scan(policy(), prefix.begin(), prefix.end(), prefix.begin());
    return prefix;
}

DeviceVector<int32_t> validPrefix(cudf::column_view values) {
    auto prefix = deviceVector<int32_t>(static_cast<size_t>(values.size()) + 1);
    auto* p = prefix.data();
    const auto* mask = values.null_count() > 0 ? values.null_mask() : nullptr;
    const auto offset = values.offset();
    kernels::forEach(values.size() + int64_t{1}, [=] __device__(int64_t i) {
        p[i] = i == 0 ? 0 : (mask == nullptr || cudf::bit_is_set(mask, offset + i - 1) ? 1 : 0);
    });
    thrust::inclusive_scan(policy(), prefix.begin(), prefix.end(), prefix.begin());
    return prefix;
}

std::unique_ptr<cudf::column> castTo(std::unique_ptr<cudf::column> c, const LogicalType& type) {
    if (type.isNested() || type.id() == TypeID::ANY) {
        return c;
    }
    const auto target = toCudfType(type);
    return c->type() == target ? std::move(c) : cudf::cast(c->view(), target, gpu::stream());
}

// One evaluation of the window functions over sorted rows.
class Evaluation {
public:
    Evaluation(const cudf::table_view& rows, const std::vector<std::string>& names, size_t numPartition,
        const std::vector<bool>& ascending, bool firstKeyNullsLargest, const SpanContext& span, SeedSource* seeds)
        : rows_(rows), names_(names), numPartition_(numPartition), ascending_(ascending),
          firstKeyNullsLargest_(firstKeyNullsLargest), span_(span), seeds_(seeds),
          n_(rows.num_rows()), part_(runsOf(keyColumns(0, numPartition), n_)) {
        if (!ascending_.empty()) {
            peer_ = std::make_unique<RunLayout>(runsOf(keyColumns(0, numPartition + ascending_.size()), n_));
        }
        const RunLayout& peers = peer_ ? *peer_ : part_;
        pos_ = Positions{part_.id.data(), part_.starts.data(), peers.id.data(), peers.starts.data(), part_.count() - 1,
            peers.count() - 1, span.headRows, span.tailRows, span.headPeerRows, span.tailPeerRows, span.headDense};
    }

    cudf::column_view column(const std::string& name) const {
        for (size_t i = 0; i < names_.size(); i++) {
            if (names_[i] == name) {
                return rows_.column(static_cast<size_type>(i));
            }
        }
        throw InternalException("window: no column " + name);
    }

    const Frame& frame(const WindowFunctionSpec& spec);
    // The rows at hand are too few for the frame or offset of `spec`: earlier rows, later rows.
    void needsMore(const WindowFunctionSpec& spec, bool& left, bool& right);
    std::vector<std::unique_ptr<cudf::column>> run(const std::vector<WindowFunctionSpec>& functions);

    std::unique_ptr<cudf::column> ranking(const WindowFunctionSpec& spec);
    std::unique_ptr<cudf::column> lagLead(const WindowFunctionSpec& spec);
    std::unique_ptr<cudf::column> frameValue(const WindowFunctionSpec& spec);
    std::unique_ptr<cudf::column> frameAggregate(const WindowFunctionSpec& spec);
    std::vector<std::unique_ptr<cudf::column>> wholePartitions(const std::vector<const WindowFunctionSpec*>& specs);
    std::unique_ptr<cudf::column> minMax(const WindowFunctionSpec& spec, const SeedFlags& flags, AggSeed head, AggSeed tail);
    std::unique_ptr<cudf::column> foldedSum(const WindowFunctionSpec& spec, const SeedFlags& flags, const AggSeed& head,
        const AggSeed& tail);
    std::unique_ptr<cudf::column> exactSum(const WindowFunctionSpec& spec, const SeedFlags& flags, const AggSeed& head,
        const AggSeed& tail);
    SeedFlags seedFlags(const WindowFunctionSpec& spec) const;

    size_type numRows() const { return n_; }

private:
    cudf::table_view keyColumns(size_t from, size_t to) const {
        std::vector<size_type> idx;
        for (size_t i = from; i < to; i++) {
            idx.push_back(static_cast<size_type>(i));
        }
        return rows_.select(idx);
    }
    std::function<cudf::column_view(const std::string&)> columns() const {
        return [this](const std::string& name) { return column(name); };
    }

    cudf::table_view rows_;
    const std::vector<std::string>& names_;
    size_t numPartition_;
    const std::vector<bool>& ascending_;
    bool firstKeyNullsLargest_; // of the ORDER BY key a RANGE frame with an offset reads
    SpanContext span_;
    SeedSource* seeds_;
    size_type n_;
    RunLayout part_;
    std::unique_ptr<RunLayout> peer_;
    Positions pos_{};
    std::map<std::string, Frame> frames_;
};

const Frame& Evaluation::frame(const WindowFunctionSpec& spec) {
    std::string key = (spec.groupsFrame ? "G" : spec.rangeFrame ? "R" : "W") + std::to_string(static_cast<int>(spec.start.kind)) + "/" +
                      std::to_string(static_cast<int>(spec.end.kind)) + "/" + std::to_string(spec.start.count.constant) + spec.start.count.column +
                      "/" + spec.start.column + "/" + std::to_string(spec.end.count.constant) + spec.end.count.column + "/" + spec.end.column +
                      "/" + spec.rangeKey;
    auto found = frames_.find(key);
    if (found != frames_.end()) {
        return found->second;
    }
    Frame f{deviceVector<int32_t>(static_cast<size_t>(n_)), deviceVector<int32_t>(static_cast<size_t>(n_))};
    kernels::ErrorFlag errors;
    auto err = errors.ref();
    auto* s = f.s.data();
    auto* e = f.e.data();
    const auto pos = pos_;
    if (!spec.rangeFrame) {
        rowsSide(s, spec.start.kind, countOf(spec.start.count, columns()), true, pos, n_, err);
        rowsSide(e, spec.end.kind, countOf(spec.end.count, columns()), false, pos, n_, err);
    } else {
        auto side = [&](int32_t* out, const WindowFrameBound& bound, bool isStart) {
            switch (bound.kind) {
            case FrameBoundKind::UNBOUNDED_PRECEDING:
            case FrameBoundKind::UNBOUNDED_FOLLOWING: {
                const bool first = bound.kind == FrameBoundKind::UNBOUNDED_PRECEDING;
                kernels::forEach(n_, [=] __device__(int64_t i) {
                    out[i] = first ? pos.ps(static_cast<size_type>(i)) : pos.pe(static_cast<size_type>(i));
                });
                break;
            }
            case FrameBoundKind::CURRENT_ROW:
                kernels::forEach(n_, [=] __device__(int64_t i) {
                    out[i] = isStart ? pos.peerStart(static_cast<size_type>(i)) : pos.peerEnd(static_cast<size_type>(i));
                });
                break;
            default:
                if (spec.groupsFrame) {
                    groupsSide(out, bound.kind, countOf(bound.count, columns()), isStart, pos, n_, err);
                    break;
                }
                const bool ascending = ascending_.empty() || ascending_[0];
                rangeSideDispatch(out, column(spec.rangeKey), column(bound.column), spec.boundsAreValues, isStart,
                    bound.kind == FrameBoundKind::PRECEDING, ascending, ascending != firstKeyNullsLargest_, pos, n_, err);
            }
        };
        side(s, spec.start, true);
        side(e, spec.end, false);
    }
    if (auto error = errors.check()) {
        throwFrameError(error->code);
    }
    // Empty frames have s = e.
    kernels::forEach(n_, [=] __device__(int64_t i) {
        if (e[i] < s[i]) {
            e[i] = s[i];
        }
    });
    return frames_.emplace(std::move(key), std::move(f)).first->second;
}

SeedFlags Evaluation::seedFlags(const WindowFunctionSpec& spec) const {
    SeedFlags flags;
    flags.partId = pos_.partId;
    flags.peerId = pos_.peerId;
    flags.lastPart = pos_.lastPart;
    flags.lastPeer = pos_.lastPeer;
    if (spec.start.kind == FrameBoundKind::UNBOUNDED_PRECEDING) {
        flags.headCount = span_.headRows;
    } else if (spec.rangeFrame && spec.start.kind == FrameBoundKind::CURRENT_ROW) {
        flags.headCount = span_.headPeerRows;
        flags.headByPeer = true;
    }
    if (spec.end.kind == FrameBoundKind::UNBOUNDED_FOLLOWING) {
        flags.tailCount = span_.tailRows;
    } else if (spec.rangeFrame && spec.end.kind == FrameBoundKind::CURRENT_ROW) {
        flags.tailCount = span_.tailPeerRows;
        flags.tailByPeer = true;
    }
    return flags;
}

void Evaluation::needsMore(const WindowFunctionSpec& spec, bool& left, bool& right) {
    const auto pos = pos_;
    const size_type lo = span_.emitLo, hi = span_.emitHi, n = n_;
    const bool mayLeft = span_.headRows > 0, mayRight = span_.tailRows > 0;
    if (!mayLeft && !mayRight) {
        return;
    }
    // Rows counted by an offset, up (+) or down (-) from the row.
    auto offsetReach = [&](kernels::In<int64_t> count, bool up) {
        if (mayLeft && !left) {
            left = firstRow(lo, hi, [=] __device__(size_type i) {
                if (pos.partId[i] != 0 || !count.valid(i)) {
                    return false;
                }
                const int64_t d = count[i];
                return (up ? i + d : i - d) < 0;
            }).has_value();
        }
        if (mayRight && !right) {
            right = firstRow(lo, hi, [=] __device__(size_type i) {
                if (pos.partId[i] != pos.lastPart || !count.valid(i)) {
                    return false;
                }
                const int64_t d = count[i];
                return (up ? i + d : i - d) >= n;
            }).has_value();
        }
    };
    if (spec.func == WindowFunc::LAG || spec.func == WindowFunc::LEAD) {
        offsetReach(countOf(spec.count, columns()), spec.func == WindowFunc::LEAD);
        return;
    }
    if (spec.func != WindowFunc::FIRST_VALUE && spec.func != WindowFunc::LAST_VALUE && spec.func != WindowFunc::NTH_VALUE &&
        spec.func != WindowFunc::AGGREGATE) {
        return;
    }
    if (!spec.rangeFrame) {
        for (const auto* b : {&spec.start, &spec.end}) {
            if (b->kind == FrameBoundKind::PRECEDING || b->kind == FrameBoundKind::FOLLOWING) {
                offsetReach(countOf(b->count, columns()), b->kind == FrameBoundKind::FOLLOWING);
            }
        }
    } else if (!spec.rangeKey.empty() || spec.groupsFrame) {
        const auto& f = frame(spec);
        const auto* s = f.s.data();
        const auto* e = f.e.data();
        const bool startMoves = spec.start.kind == FrameBoundKind::PRECEDING || spec.start.kind == FrameBoundKind::FOLLOWING;
        const bool endMoves = spec.end.kind == FrameBoundKind::PRECEDING || spec.end.kind == FrameBoundKind::FOLLOWING;
        if (mayLeft && !left) {
            left = firstRow(lo, hi, [=] __device__(size_type i) {
                return pos.partId[i] == 0 && ((startMoves && s[i] == 0) || (endMoves && e[i] == 0));
            }).has_value();
        }
        if (mayRight && !right) {
            right = firstRow(lo, hi, [=] __device__(size_type i) {
                return pos.partId[i] == pos.lastPart && ((startMoves && s[i] == n) || (endMoves && e[i] == n));
            }).has_value();
        }
    }
    if (spec.func == WindowFunc::NTH_VALUE && mayRight && !right) {
        // The n-th row of a frame whose end lies past these rows.
        const auto count = countOf(spec.count, columns());
        const auto& f = frame(spec);
        const auto* s = f.s.data();
        const auto flags = seedFlags(spec);
        right = firstRow(lo, hi, [=] __device__(size_type i) {
            if (!count.valid(i) || !flags.tail(i)) {
                return false;
            }
            const int64_t start = flags.head(i) ? s[i] - flags.headCount : s[i];
            return start + count[i] - 1 >= n;
        }).has_value();
    }
}

std::unique_ptr<cudf::column> Evaluation::ranking(const WindowFunctionSpec& spec) {
    const auto pos = pos_;
    const auto n = n_;
    switch (spec.func) {
    case WindowFunc::ROW_NUMBER:
        return kernels::map<int64_t>(I64, n, [=] __device__(size_type i, int64_t& out) {
            out = pos.index(i) + 1;
            return true;
        });
    case WindowFunc::RANK:
        return kernels::map<int64_t>(I64, n, [=] __device__(size_type i, int64_t& out) {
            out = pos.peerIndex(i) + 1;
            return true;
        });
    case WindowFunc::DENSE_RANK:
        return kernels::map<int64_t>(I64, n, [=] __device__(size_type i, int64_t& out) {
            out = pos.dense(i) + 1;
            return true;
        });
    case WindowFunc::PERCENT_RANK:
        return kernels::map<double>(F64, n, [=] __device__(size_type i, double& out) {
            const int64_t size = pos.size(i);
            out = size <= 1 ? 0.0 : static_cast<double>(pos.peerIndex(i)) / static_cast<double>(size - 1);
            return true;
        });
    case WindowFunc::CUME_DIST:
        return kernels::map<double>(F64, n, [=] __device__(size_type i, double& out) {
            out = static_cast<double>(pos.peerLimit(i)) / static_cast<double>(pos.size(i));
            return true;
        });
    case WindowFunc::NTILE: {
        const auto buckets = countOf(spec.count, columns());
        kernels::ErrorFlag errors;
        auto err = errors.ref();
        auto result = kernels::map<int64_t>(I64, n, [=] __device__(size_type i, int64_t& out) {
            if (!buckets.valid(i)) {
                return false;
            }
            const int64_t b = buckets[i];
            if (b <= 0) {
                err.raise(i, ERROR_BUCKETS);
                return false;
            }
            // The first size % b buckets have one row more.
            const int64_t size = pos.size(i), index = pos.index(i);
            const int64_t small = size / b, large = size % b;
            const int64_t inLarge = large * (small + 1);
            out = index < inLarge ? index / (small + 1) + 1 : large + (index - inLarge) / small + 1;
            return true;
        });
        if (auto error = errors.check()) {
            throwFrameError(error->code);
        }
        return result;
    }
    default: throw InternalException("not a ranking function");
    }
}

std::unique_ptr<cudf::column> Evaluation::lagLead(const WindowFunctionSpec& spec) {
    const auto pos = pos_;
    const auto count = countOf(spec.count, columns());
    const bool isLag = spec.func == WindowFunc::LAG;
    auto map = kernels::map<int32_t>(I32, n_, [=] __device__(size_type i, int32_t& out) {
        out = -1;
        if (!count.valid(i)) {
            return true;
        }
        const int64_t d = count[i];
        const int64_t target = isLag ? i - d : i + d;
        if (target >= pos.ps(i) && target < pos.pe(i)) {
            out = static_cast<int32_t>(target);
        }
        return true;
    });
    auto gathered = gatherTable(cudf::table_view({column(spec.arg)}), map->view(), true);
    auto columns = gathered->release();
    if (spec.defaultColumn.empty()) {
        return std::move(columns[0]);
    }
    const auto* m = map->view().data<int32_t>();
    auto useDefault = kernels::map<bool>(B8, n_, [=] __device__(size_type i, bool& out) {
        out = count.valid(i) && m[i] < 0;
        return true;
    });
    return cudf::copy_if_else(column(spec.defaultColumn), columns[0]->view(), useDefault->view(), gpu::stream());
}

std::unique_ptr<cudf::column> Evaluation::frameValue(const WindowFunctionSpec& spec) {
    const auto& f = frame(spec);
    const auto* s = f.s.data();
    const auto* e = f.e.data();
    const auto flags = seedFlags(spec);
    const auto n = n_;
    const auto func = spec.func;
    const auto count = func == WindowFunc::NTH_VALUE ? countOf(spec.count, columns()) : kernels::inConstant<int64_t>(true, 1);
    kernels::ErrorFlag errors;
    auto err = errors.ref();
    // The row in a frame: relative to these rows, negative or past them when it lies out there.
    auto targets = deviceVector<int64_t>(static_cast<size_t>(n));
    constexpr int64_t NONE = std::numeric_limits<int64_t>::max();
    auto* t = targets.data();
    kernels::forEach(n, [=] __device__(int64_t row) {
        const auto i = static_cast<size_type>(row);
        const int64_t start = s[i] - (flags.head(i) ? flags.headCount : 0);
        const int64_t end = e[i] + (flags.tail(i) ? flags.tailCount : 0);
        int64_t target = NONE;
        if (func == WindowFunc::LAST_VALUE) {
            target = end > start ? end - 1 : NONE;
        } else if (count.valid(i)) {
            const int64_t nth = count[i];
            if (nth <= 0) {
                err.raise(row, ERROR_NTH);
            } else if (start + nth - 1 < end) {
                target = start + nth - 1;
            }
        }
        t[i] = target;
    });
    if (auto error = errors.check()) {
        throwFrameError(error->code);
    }
    auto map = kernels::map<int32_t>(I32, n, [=] __device__(size_type i, int32_t& out) {
        out = t[i] >= 0 && t[i] < n ? static_cast<int32_t>(t[i]) : -1;
        return true;
    });
    auto gathered = gatherTable(cudf::table_view({column(spec.arg)}), map->view(), true);
    auto result = std::move(gathered->release()[0]);
    // A row past these rows: at most one each way, the same for all rows of the first or last run.
    auto seedAt = [&](bool below) {
        if ((below ? flags.headCount : flags.tailCount) == 0) {
            return;
        }
        const auto found = firstRow(0, n, [=] __device__(size_type i) { return t[i] != NONE && (below ? t[i] < 0 : t[i] >= n); });
        if (!found) {
            return;
        }
        const auto position = targets.element(static_cast<size_t>(*found), gpu::stream());
        auto value = seeds_->valueAt(spec.arg, position);
        auto mask = kernels::map<bool>(B8, n, [=] __device__(size_type i, bool& out) {
            out = t[i] == position;
            return true;
        });
        auto scalar = cudf::get_element(value->view(), 0, gpu::stream());
        result = cudf::copy_if_else(*scalar, result->view(), mask->view(), gpu::stream());
    };
    seedAt(true);
    seedAt(false);
    return result;
}

std::unique_ptr<cudf::column> Evaluation::exactSum(const WindowFunctionSpec& spec, const SeedFlags& flags, const AggSeed& head,
    const AggSeed& tail) {
    const auto values = column(spec.arg);
    const auto& f = frame(spec);
    const auto* s = f.s.data();
    const auto* e = f.e.data();
    auto sums = exactPrefix(values);
    auto valid = validPrefix(values);
    const auto* p = sums.data();
    const auto* c = valid.data();
    const int64_t headCount = head.count, tailCount = tail.count;
    const Halves headSum(head.exact), tailSum(tail.exact);
    const bool toInt64 = spec.type.id() == TypeID::INT64;
    const size_type lo = span_.emitLo, hi = span_.emitHi;
    kernels::ErrorFlag errors;
    auto err = errors.ref();
    std::unique_ptr<cudf::column> result;
    if (aggregateName(spec) == "AVG") {
        const double divisor = decimalDivisor(values.type().scale());
        return kernels::map<double>(F64, n_, [=] __device__(size_type i, double& out) {
            const bool h = flags.head(i), t = flags.tail(i);
            const int64_t count = c[e[i]] - c[s[i]] + (h ? headCount : 0) + (t ? tailCount : 0);
            if (count == 0) {
                return false;
            }
            const Wide sum = static_cast<Wide>(p[e[i]] - p[s[i]]) + (h ? headSum.value() : Wide{0}) + (t ? tailSum.value() : Wide{0});
            out = exactAverage(sum, static_cast<uint64_t>(count)) / divisor;
            return true;
        });
    }
    if (toInt64) {
        result = kernels::map<int64_t>(I64, n_, [=] __device__(size_type i, int64_t& out) {
            const bool h = flags.head(i), t = flags.tail(i);
            if (c[e[i]] - c[s[i]] + (h ? headCount : 0) + (t ? tailCount : 0) == 0) {
                return false;
            }
            const Wide sum = static_cast<Wide>(p[e[i]] - p[s[i]]) + (h ? headSum.value() : Wide{0}) + (t ? tailSum.value() : Wide{0});
            if (sum > INT64_MAX || sum < INT64_MIN) {
                if (i >= lo && i < hi) {
                    err.raise(i);
                }
                return false;
            }
            out = static_cast<int64_t>(sum);
            return true;
        });
    } else {
        const cudf::data_type wide{cudf::type_id::DECIMAL128, values.type().scale()};
        result = kernels::map<Wide>(wide, n_, [=] __device__(size_type i, Wide& out) {
            const bool h = flags.head(i), t = flags.tail(i);
            if (c[e[i]] - c[s[i]] + (h ? headCount : 0) + (t ? tailCount : 0) == 0) {
                return false;
            }
            out = static_cast<Wide>(p[e[i]] - p[s[i]]) + (h ? headSum.value() : Wide{0}) + (t ? tailSum.value() : Wide{0});
            return true;
        });
    }
    if (errors.check()) {
        throw OverflowException("SUM is not within INT64 range.");
    }
    return castTo(std::move(result), spec.type);
}

std::unique_ptr<cudf::column> Evaluation::foldedSum(const WindowFunctionSpec& spec, const SeedFlags& flags, const AggSeed& head,
    const AggSeed& tail) {
    auto casted = column(spec.arg).type() == F64 ? nullptr : cudf::cast(column(spec.arg), F64, gpu::stream());
    const auto values = casted ? casted->view() : column(spec.arg);
    const auto in = kernels::inColumn<double>(values);
    const auto& f = frame(spec);
    const auto* s = f.s.data();
    const auto* e = f.e.data();
    auto plain = deviceVector<double>(static_cast<size_t>(n_));
    auto* v = plain.data();
    kernels::forEach(n_, [=] __device__(int64_t i) { v[i] = in.valid(static_cast<size_type>(i)) ? in[static_cast<size_type>(i)] : 0.0; });
    auto folded = frameFold<SumOp>(plain.data(), s, e, pos_.partId, pos_.partStarts, n_);
    auto valid = validPrefix(values);
    const auto* c = valid.data();
    const auto* sum = folded.data();
    const int64_t headCount = head.count, tailCount = tail.count;
    const double headSum = head.real, tailSum = tail.real;
    const bool average = aggregateName(spec) == "AVG";
    return kernels::map<double>(F64, n_, [=] __device__(size_type i, double& out) {
        const bool h = flags.head(i), t = flags.tail(i);
        const int64_t count = c[e[i]] - c[s[i]] + (h ? headCount : 0) + (t ? tailCount : 0);
        if (count == 0) {
            return false;
        }
        double total = sum[i];
        if (h) {
            total = headSum + total;
        }
        if (t) {
            total = total + tailSum;
        }
        out = average ? total / static_cast<double>(count) : total;
        return true;
    });
}

std::unique_ptr<cudf::column> Evaluation::minMax(const WindowFunctionSpec& spec, const SeedFlags& flags, AggSeed head, AggSeed tail) {
    const bool isMin = aggregateName(spec) == "MIN";
    // Values with whatever seeds there are behind them: dense ranks order any type.
    std::vector<cudf::column_view> parts{column(spec.arg)};
    const bool hasHead = head.value != nullptr, hasTail = tail.value != nullptr;
    if (hasHead) {
        parts.push_back(head.value->view());
    }
    if (hasTail) {
        parts.push_back(tail.value->view());
    }
    std::unique_ptr<cudf::column> joined;
    if (parts.size() > 1) {
        joined = cudf::concatenate(parts, gpu::stream());
    }
    const cudf::column_view all = joined ? joined->view() : parts[0];
    auto ranks = cudf::rank(all, cudf::rank_method::DENSE, cudf::order::ASCENDING, cudf::null_policy::EXCLUDE,
        cudf::null_order::AFTER, false, gpu::stream());
    const auto in = kernels::inColumn<int32_t>(ranks->view());
    const int32_t none = isMin ? MinOp::identity() : MaxOp::identity();
    auto plain = deviceVector<int32_t>(static_cast<size_t>(n_));
    auto* v = plain.data();
    kernels::forEach(n_, [=] __device__(int64_t i) { v[i] = in.valid(static_cast<size_type>(i)) ? in[static_cast<size_type>(i)] : none; });
    const auto& f = frame(spec);
    auto folded = isMin ? frameFold<MinOp>(plain.data(), f.s.data(), f.e.data(), pos_.partId, pos_.partStarts, n_)
                        : frameFold<MaxOp>(plain.data(), f.s.data(), f.e.data(), pos_.partId, pos_.partStarts, n_);
    const auto* r = folded.data();
    // The first row of every rank: equal values may differ in bits (-0.0, 0.0).
    const auto total = all.size();
    auto firstOf = deviceVector<int32_t>(static_cast<size_t>(total) + 2);
    auto* rep = firstOf.data();
    kernels::forEach(total + int64_t{2}, [=] __device__(int64_t i) { rep[i] = std::numeric_limits<int32_t>::max(); });
    kernels::forEach(total, [=] __device__(int64_t i) {
        if (in.valid(static_cast<size_type>(i))) {
            atomicMin(rep + in[static_cast<size_type>(i)], static_cast<int32_t>(i));
        }
    });
    const auto n = n_;
    // A seed is a value, never NULL.
    auto seedRank = [&](size_type row) {
        int32_t value = 0;
        GG_CUDA_CHECK(cudaMemcpyAsync(&value, ranks->view().data<int32_t>() + row, sizeof(int32_t), cudaMemcpyDeviceToHost,
            gpu::stream().get()));
        gpu::stream().sync();
        return value;
    };
    const int32_t rankH = hasHead ? seedRank(n) : none;
    const int32_t rankT = hasTail ? seedRank(n + (hasHead ? 1 : 0)) : none;
    auto map = kernels::map<int32_t>(I32, n, [=] __device__(size_type i, int32_t& out) {
        int32_t best = r[i];
        if (flags.head(i)) {
            best = isMin ? MinOp::apply(best, rankH) : MaxOp::apply(best, rankH);
        }
        if (flags.tail(i)) {
            best = isMin ? MinOp::apply(best, rankT) : MaxOp::apply(best, rankT);
        }
        out = best == none ? -1 : rep[best];
        return true;
    });
    auto gathered = gatherTable(cudf::table_view({all}), map->view(), true);
    return std::move(gathered->release()[0]);
}

std::unique_ptr<cudf::column> Evaluation::frameAggregate(const WindowFunctionSpec& spec) {
    const auto name = aggregateName(spec);
    const auto flags = seedFlags(spec);
    const auto& f = frame(spec);
    const auto* s = f.s.data();
    const auto* e = f.e.data();
    const auto n = n_;
    if (name == "COUNT_STAR") {
        return kernels::map<int64_t>(I64, n, [=] __device__(size_type i, int64_t& out) {
            out = e[i] - s[i] + (flags.head(i) ? flags.headCount : 0) + (flags.tail(i) ? flags.tailCount : 0);
            return true;
        });
    }
    AggSeed head, tail;
    if (flags.headCount > 0) {
        head = seeds_->aggregate(spec, -flags.headCount, 0);
    }
    if (flags.tailCount > 0) {
        tail = seeds_->aggregate(spec, n, n + flags.tailCount);
    }
    if (name == "COUNT") {
        auto valid = validPrefix(column(spec.arg));
        const auto* c = valid.data();
        const int64_t headCount = head.count, tailCount = tail.count;
        return kernels::map<int64_t>(I64, n, [=] __device__(size_type i, int64_t& out) {
            out = c[e[i]] - c[s[i]] + (flags.head(i) ? headCount : 0) + (flags.tail(i) ? tailCount : 0);
            return true;
        });
    }
    if (name == "MIN" || name == "MAX") {
        return minMax(spec, flags, std::move(head), std::move(tail));
    }
    const auto argType = spec.aggregate->children[0]->type;
    if ((name == "SUM" || name == "AVG") && argType.id() != TypeID::DOUBLE) {
        return exactSum(spec, flags, head, tail);
    }
    return foldedSum(spec, flags, head, tail);
}

// The engine's own group-by, one group per partition: `OVER (PARTITION BY k)` equals GROUP BY k to the
// bit, overflow rules included.
std::vector<std::unique_ptr<cudf::column>> Evaluation::wholePartitions(const std::vector<const WindowFunctionSpec*>& specs) {
    const cudf::column_view ids(I32, n_, part_.id.data(), nullptr, 0);
    std::vector<creekdb::AggregateInput> inputs;
    for (const auto* spec : specs) {
        inputs.push_back({spec->aggregate.get(), spec->arg.empty() ? ids : column(spec->arg)});
    }
    auto grouped = creekdb::groupByAggregate(cudf::table_view({ids}), inputs);
    // Row of the groups' table per partition, then per row.
    auto rowOf = deviceVector<int32_t>(static_cast<size_t>(part_.count()));
    auto* r = rowOf.data();
    const auto* keys = grouped.keys->view().column(0).data<int32_t>();
    kernels::forEach(grouped.keys->num_rows(), [=] __device__(int64_t g) { r[keys[g]] = static_cast<int32_t>(g); });
    const auto* id = part_.id.data();
    auto map = kernels::map<int32_t>(I32, n_, [=] __device__(size_type i, int32_t& out) {
        out = r[id[i]];
        return true;
    });
    std::vector<std::unique_ptr<cudf::column>> out;
    for (size_t i = 0; i < specs.size(); i++) {
        auto gathered = gatherTable(cudf::table_view({grouped.values[i]->view()}), map->view());
        out.push_back(castTo(std::move(gathered->release()[0]), specs[i]->type));
    }
    return out;
}

std::vector<std::unique_ptr<cudf::column>> Evaluation::run(const std::vector<WindowFunctionSpec>& functions) {
    std::vector<std::unique_ptr<cudf::column>> out(functions.size());
    // Whole partitions together: one group-by, when no partition reaches past these rows.
    const bool spanning = span_.headRows > 0 || span_.tailRows > 0;
    std::vector<const WindowFunctionSpec*> whole;
    std::vector<size_t> wholeAt;
    for (size_t i = 0; i < functions.size(); i++) {
        const auto& spec = functions[i];
        if (spec.func == WindowFunc::AGGREGATE && isWholePartition(spec) && !spanning) {
            whole.push_back(&spec);
            wholeAt.push_back(i);
        }
    }
    if (!whole.empty()) {
        auto columns = wholePartitions(whole);
        for (size_t i = 0; i < whole.size(); i++) {
            out[wholeAt[i]] = std::move(columns[i]);
        }
    }
    for (size_t i = 0; i < functions.size(); i++) {
        if (out[i]) {
            continue;
        }
        const auto& spec = functions[i];
        switch (spec.func) {
        case WindowFunc::ROW_NUMBER:
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST:
        case WindowFunc::NTILE: out[i] = ranking(spec); break;
        case WindowFunc::LAG:
        case WindowFunc::LEAD: out[i] = lagLead(spec); break;
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE: out[i] = frameValue(spec); break;
        case WindowFunc::AGGREGATE: out[i] = frameAggregate(spec); break;
        }
    }
    return out;
}

// Keeps every stride-th row.
std::unique_ptr<cudf::table> everyNth(const cudf::table_view& t, int64_t stride) {
    const auto count = static_cast<size_type>((t.num_rows() + stride - 1) / stride);
    auto map = gpu::int64Sequence(0, count, stride);
    return gatherTable(t, map->view());
}

} // namespace

// ---- the operator -----------------------------------------------------------------------------


// Whether the order among peers can show in a result.
bool Window::orderSensitive() const {
    for (const auto& f : functions_) {
        switch (f.func) {
        case WindowFunc::RANK:
        case WindowFunc::DENSE_RANK:
        case WindowFunc::PERCENT_RANK:
        case WindowFunc::CUME_DIST: break;
        case WindowFunc::AGGREGATE: {
            if (!f.rangeFrame) {
                return true;
            }
            // The bits of a folded float sum depend on the positions.
            const auto name = f.aggregate->aggregate->name;
            if ((name == "AVG" || name == "SUM") && !isWholePartition(f) && !f.aggregate->children.empty() &&
                f.aggregate->children[0]->type.id() == TypeID::DOUBLE) {
                return true;
            }
            break;
        }
        default: return true;
        }
    }
    return false;
}

size_t Window::workPerRow() const {
    size_t work = 20; // run ids of partitions and peers, the sort's order
    for (const auto& f : functions_) {
        switch (f.func) {
        case WindowFunc::LAG:
        case WindowFunc::LEAD: work += 16; break;
        case WindowFunc::FIRST_VALUE:
        case WindowFunc::LAST_VALUE:
        case WindowFunc::NTH_VALUE: work += 28; break;
        case WindowFunc::AGGREGATE: {
            const auto name = f.aggregate->aggregate->name;
            if (name == "COUNT_STAR" || name == "COUNT") {
                work += 20;
            } else if (name == "SUM" && f.aggregate->children[0]->type.id() != TypeID::DOUBLE) {
                work += 44;
            } else {
                work += 56;
            }
            break;
        }
        default: work += 8;
        }
    }
    return work;
}

std::string Window::details() const {
    std::string s;
    if (!partitionKeys_.empty()) {
        s += "PARTITION BY ";
        for (size_t i = 0; i < partitionKeys_.size(); i++) {
            s += (i ? ", " : "") + partitionKeys_[i];
        }
        s += "; ";
    }
    if (!orderKeys_.empty()) {
        s += "ORDER BY ";
        for (size_t i = 0; i < orderKeys_.size(); i++) {
            s += (i ? ", " : "") + orderKeys_[i].column + (orderKeys_[i].ascending ? "" : " DESC");
        }
        s += "; ";
    }
    for (size_t i = 0; i < functions_.size(); i++) {
        s += (i ? ", " : "") + functions_[i].display + " AS " + functions_[i].output;
    }
    if (spilledCount_ > 0) {
        s += " (spilled to " + std::to_string(spilledCount_) + " host partitions";
        if (spilledRuns_ > 0) {
            s += ", " + std::to_string(spilledRuns_) + " sorted runs";
        }
        s += ")";
    } else if (plannedPartitions_ > 0) {
        s += " (spill planned: " + std::to_string(plannedPartitions_) + " host partitions)";
    }
    return s;
}

void Window::sortColumns(bool partitionOnly, std::vector<size_type>& columns, std::vector<cudf::order>& order,
    std::vector<cudf::null_order>& nulls) const {
    auto add = [&](const std::string& name, cudf::order o, cudf::null_order n) {
        const auto idx = static_cast<size_type>(input_.require(name));
        if (std::find(columns.begin(), columns.end(), idx) == columns.end()) {
            columns.push_back(idx);
            order.push_back(o);
            nulls.push_back(n);
        }
    };
    for (const auto& k : partitionKeys_) {
        add(k, cudf::order::ASCENDING, cudf::null_order::AFTER);
    }
    if (partitionOnly) {
        return;
    }
    for (const auto& k : orderKeys_) {
        add(k.column, k.ascending ? cudf::order::ASCENDING : cudf::order::DESCENDING, k.nullOrder());
    }
    if (tieBreak_) {
        for (size_t i = 0; i < input_.size(); i++) {
            if (!input_.types[i].isNested() && toCudfType(input_.types[i]).id() != cudf::type_id::STRUCT) {
                add(input_.names[i], cudf::order::ASCENDING, cudf::null_order::AFTER);
            }
        }
    }
}

std::unique_ptr<cudf::column> Window::sortOrder(const cudf::table_view& rows) const {
    std::vector<size_type> columns;
    std::vector<cudf::order> order;
    std::vector<cudf::null_order> nulls;
    sortColumns(false, columns, order, nulls);
    // Spilled rows carry their arrival number behind the input's columns.
    if (rows.num_columns() > static_cast<size_type>(input_.size())) {
        columns.push_back(static_cast<size_type>(input_.size()));
        order.push_back(cudf::order::ASCENDING);
        nulls.push_back(cudf::null_order::AFTER);
    }
    if (columns.empty()) {
        return nullptr;
    }
    return cudf::stable_sorted_order(rows.select(columns), order, nulls, gpu::stream());
}

Chunk Window::computeWhole(std::unique_ptr<cudf::table> input) {
    if (auto order = sortOrder(input->view())) {
        auto sorted = gatherTable(input->view(), order->view());
        input = std::move(sorted);
    }
    std::vector<size_type> idx;
    for (const auto& name : compute_) {
        idx.push_back(static_cast<size_type>(input_.require(name)));
    }
    std::vector<bool> ascending;
    for (const auto& k : orderKeys_) {
        ascending.push_back(k.ascending);
    }
    SpanContext span;
    span.emitHi = input->num_rows();
    Evaluation eval(input->view().select(idx), compute_, partitionKeys_.size(), ascending,
        orderKeys_.empty() || orderKeys_[0].nullsLargest, span, nullptr);
    auto results = eval.run(functions_);
    auto columns = input->release();
    columns.resize(input_.size()); // the arrival number goes
    for (auto& r : results) {
        columns.push_back(std::move(r));
    }
    return output(std::make_unique<cudf::table>(std::move(columns)));
}

// ---- spill ------------------------------------------------------------------------------------

struct Window::Spill : public SeedSource {
    struct Run {
        std::unique_ptr<HostTable> compute;
        std::unique_ptr<HostTable> payload;
        int64_t base = 0;
        size_type rows = 0;
        // Inside the run.
        int32_t partFirstEnd = 0, partLastStart = 0, peerFirstEnd = 0, peerLastStart = 0;
        int32_t peers = 0, peersInLastPart = 0;
        bool continuesPart = false, continuesPeer = false;
        // Derived over all runs, in rows from the start of everything.
        int64_t partStart = 0, partEnd = 0, peerStart = 0, peerEnd = 0, denseBefore = 0;
    };

    Window& op;
    size_t budget;
    bool partitionOnly;
    std::unique_ptr<SpillPartitions> raw = std::make_unique<SpillPartitions>(1);
    int64_t rows = 0;
    int64_t stride = 64;
    std::unique_ptr<cudf::table> sample;
    std::unique_ptr<SpillPartitions> ranges;
    int range = -1;
    std::vector<Run> runs;
    size_t nextRun = 0;
    std::unique_ptr<cudf::table> lastKeys; // the keys of the last row of the last run built
    std::vector<size_type> computeIdx, payloadIdx;
    int64_t slabBase = 0;
    int currentRange = 0;
    std::vector<bool> ascending;

    // Function results over whole runs and parts of them, each computed once (spill path only: a
    // few hundred small values).
    struct Piece {
        int64_t count = 0;
        Wide exact = 0;
        double real = 0;
        std::shared_ptr<cudf::column> value;
    };
    std::map<std::tuple<std::string, size_t, int64_t, int64_t>, Piece> pieces;
    std::map<std::pair<std::string, int64_t>, std::shared_ptr<cudf::column>> fetched;

    Spill(Window& window, size_t bytes) : op(window), budget(std::max<size_t>(bytes, 1024)), partitionOnly(!window.partitionKeys_.empty()) {
        for (const auto& name : op.compute_) {
            computeIdx.push_back(static_cast<size_type>(op.input_.require(name)));
        }
        for (size_t i = 0; i < op.input_.size(); i++) {
            if (std::find(computeIdx.begin(), computeIdx.end(), static_cast<size_type>(i)) == computeIdx.end()) {
                payloadIdx.push_back(static_cast<size_type>(i));
            }
        }
        for (const auto& k : op.orderKeys_) {
            ascending.push_back(k.ascending);
        }
    }

    // The key columns splitters are made of; with the arrival number in a total order.
    void splitColumns(bool byPartition, std::vector<size_type>& columns, std::vector<cudf::order>& order,
        std::vector<cudf::null_order>& nulls) const {
        op.sortColumns(byPartition, columns, order, nulls);
        if (!byPartition) {
            columns.push_back(static_cast<size_type>(op.input_.size()));
            order.push_back(cudf::order::ASCENDING);
            nulls.push_back(cudf::null_order::AFTER);
        }
    }

    void addRaw(const cudf::table_view& chunk) {
        const auto n = chunk.num_rows();
        auto sequence = gpu::int64Sequence(rows, n);
        std::vector<cudf::column_view> views;
        for (auto c : chunk) {
            views.push_back(c);
        }
        views.push_back(sequence->view());
        cudf::table_view withSequence(views);
        rows += n;
        std::vector<size_type> columns;
        std::vector<cudf::order> order;
        std::vector<cudf::null_order> nulls;
        splitColumns(partitionOnly, columns, order, nulls);
        auto more = everyNth(withSequence.select(columns), stride);
        if (sample) {
            sample = cudf::concatenate(std::vector<cudf::table_view>{sample->view(), more->view()}, gpu::stream());
        } else {
            sample = std::move(more);
        }
        if (sample->alloc_size() > budget / 8) {
            sample = everyNth(sample->view(), 2);
            stride *= 2;
        }
        raw->add(0, withSequence);
    }

    std::unique_ptr<cudf::table> splittersFrom(const cudf::table_view& keys, const std::vector<cudf::order>& order,
        const std::vector<cudf::null_order>& nulls, int parts) const {
        auto sorted = cudf::sort(keys, order, nulls, gpu::stream());
        const int64_t n = sorted->num_rows();
        std::vector<Value> positions;
        for (int p = 1; p < parts; p++) {
            positions.emplace_back(n * p / parts);
        }
        auto map = makeColumn(positions, TypeID::INT64);
        return gatherTable(sorted->view(), map->view());
    }

    void route(const std::vector<HostTable>& from, SpillPartitions& to, const cudf::table_view& splitters,
        const std::vector<size_type>& columns, const std::vector<cudf::order>& order,
        const std::vector<cudf::null_order>& nulls) const {
        for (const auto& piece : from) {
            auto t = piece.toDevice();
            auto position = cudf::upper_bound(splitters, t->view().select(columns), order, nulls, gpu::stream());
            to.addRanged(t->view(), position->view());
        }
    }

    // What rows take on the device while they are computed.
    size_t weightOf(const std::vector<HostTable>& pieces) const {
        size_t weight = 0;
        for (const auto& piece : pieces) {
            weight += piece.bytes() + static_cast<size_t>(piece.numRows()) * op.workPerRow();
        }
        return weight;
    }

    void finishInput() {
        const size_t total = weightOf(raw->pieces(0));
        if (!partitionOnly) {
            ranges = std::move(raw);
            op.spilledCount_ = 1;
            return;
        }
        const int parts = std::clamp<int>(static_cast<int>(std::ceil(static_cast<double>(total) / std::max<double>(static_cast<double>(budget) / 2, 1))),
            std::max(2, op.plannedPartitions_), 256);
        std::vector<size_type> columns;
        std::vector<cudf::order> order;
        std::vector<cudf::null_order> nulls;
        splitColumns(true, columns, order, nulls);
        auto splitters = splittersFrom(sample->view(), order, nulls, parts);
        ranges = std::make_unique<SpillPartitions>(parts);
        op.spilledCount_ = parts;
        route(raw->pieces(0), *ranges, splitters->view(), columns, order, nulls);
        raw.reset();
        sample.reset();
    }

    // Sorted runs of about a third of the budget from these pieces: three of them go on the device.
    void appendRuns(const std::vector<HostTable>& from, std::unique_ptr<cudf::table> sampled) {
        const size_t bytes = weightOf(from);
        int64_t count = 0;
        for (const auto& piece : from) {
            count += piece.numRows();
        }
        const size_t target = std::max<size_t>(budget / 3, 512);
        if (bytes <= target || count < 16) {
            std::vector<std::unique_ptr<cudf::table>> tables;
            std::vector<cudf::table_view> views;
            for (const auto& piece : from) {
                tables.push_back(piece.toDevice());
                views.push_back(tables.back()->view());
            }
            if (views.empty()) {
                return;
            }
            makeRun(views.size() == 1 ? std::move(tables[0]) : cudf::concatenate(views, gpu::stream()));
            return;
        }
        // 20% in hand: splitters are estimates.
        const int parts = std::clamp<int>(static_cast<int>(std::ceil(1.2 * static_cast<double>(bytes) / static_cast<double>(target))), 2, 256);
        std::vector<size_type> columns;
        std::vector<cudf::order> order;
        std::vector<cudf::null_order> nulls;
        splitColumns(false, columns, order, nulls);
        const bool freshSample = !sampled;
        if (!sampled) {
            const int64_t every = std::max<int64_t>(1, count / (int64_t{parts} * 64));
            std::vector<std::unique_ptr<cudf::table>> taken;
            std::vector<cudf::table_view> views;
            for (const auto& piece : from) {
                auto t = piece.toDevice();
                taken.push_back(everyNth(t->view().select(columns), every));
                views.push_back(taken.back()->view());
            }
            sampled = cudf::concatenate(views, gpu::stream());
        }
        auto splitters = splittersFrom(sampled->view(), order, nulls, parts);
        sampled.reset();
        SpillPartitions sub(parts);
        route(from, sub, splitters->view(), columns, order, nulls);
        splitters.reset();
        for (int p = 0; p < parts; p++) {
            size_t partRows = 0;
            for (const auto& piece : sub.pieces(p)) {
                partRows += static_cast<size_t>(piece.numRows());
            }
            if (partRows == static_cast<size_t>(count) && freshSample) {
                // Nothing split them: no progress to be had from more sampling.
                std::vector<std::unique_ptr<cudf::table>> tables;
                std::vector<cudf::table_view> views;
                for (const auto& piece : sub.pieces(p)) {
                    tables.push_back(piece.toDevice());
                    views.push_back(tables.back()->view());
                }
                makeRun(cudf::concatenate(views, gpu::stream()));
            } else {
                appendRuns(sub.pieces(p), nullptr);
            }
            sub.clear(p);
        }
    }

    void makeRun(std::unique_ptr<cudf::table> input) {
        if (input->num_rows() == 0) {
            return;
        }
        auto order = op.sortOrder(input->view());
        if (order) {
            input = gatherTable(input->view(), order->view());
            order.reset();
        }
        const auto view = input->view();
        const auto compute = view.select(computeIdx);
        const auto n = view.num_rows();
        const size_t numPartition = op.partitionKeys_.size();
        const size_t numKeys = numPartition + op.orderKeys_.size();
        std::vector<size_type> partIdx, keyIdx;
        for (size_t i = 0; i < numKeys; i++) {
            keyIdx.push_back(static_cast<size_type>(i));
            if (i < numPartition) {
                partIdx.push_back(static_cast<size_type>(i));
            }
        }
        auto part = runsOf(compute.select(partIdx), n);
        auto peer = runsOf(compute.select(keyIdx), n);
        Run run;
        run.rows = n;
        run.base = runs.empty() ? 0 : runs.back().base + runs.back().rows;
        run.partFirstEnd = part.starts.element(1, gpu::stream());
        run.partLastStart = part.starts.element(static_cast<size_t>(part.count()) - 1, gpu::stream());
        run.peerFirstEnd = peer.starts.element(1, gpu::stream());
        run.peerLastStart = peer.starts.element(static_cast<size_t>(peer.count()) - 1, gpu::stream());
        run.peers = peer.count();
        run.peersInLastPart = peer.count() - peer.id.element(static_cast<size_t>(run.partLastStart), gpu::stream());
        if (!runs.empty()) {
            if (numKeys == 0) {
                run.continuesPart = run.continuesPeer = true;
            } else {
                auto first = cudf::slice(compute.select(keyIdx), {0, 1})[0];
                run.continuesPart = numPartition == 0 || cudf::tables_equal(lastKeys->view().select(partIdx),
                                                             first.select(partIdx), cudf::null_equality::EQUAL, gpu::stream());
                run.continuesPeer = run.continuesPart &&
                                    cudf::tables_equal(lastKeys->view(), first, cudf::null_equality::EQUAL, gpu::stream());
            }
        }
        if (numKeys > 0) {
            auto last = cudf::slice(compute.select(keyIdx), {n - 1, n})[0];
            lastKeys = std::make_unique<cudf::table>(last, gpu::stream());
        }
        // Nothing else looks at these: their device copies go when the copies to host are done.
        run.compute = std::make_unique<HostTable>(compute);
        run.compute->finishTransfer();
        if (!payloadIdx.empty()) {
            run.payload = std::make_unique<HostTable>(view.select(payloadIdx));
            run.payload->finishTransfer();
        }
        runs.push_back(std::move(run));
        op.spilledRuns_++;
    }

    void deriveEdges() {
        for (size_t i = 0; i < runs.size(); i++) {
            auto& r = runs[i];
            r.partStart = r.continuesPart ? (runs[i - 1].partLastStart > 0 ? runs[i - 1].base + runs[i - 1].partLastStart : runs[i - 1].partStart)
                                          : r.base;
            r.peerStart = r.continuesPeer ? (runs[i - 1].peerLastStart > 0 ? runs[i - 1].base + runs[i - 1].peerLastStart : runs[i - 1].peerStart)
                                          : r.base;
            if (r.continuesPart) {
                const auto& p = runs[i - 1];
                const int64_t atEnd = p.partLastStart > 0 ? p.peersInLastPart : p.denseBefore + p.peers;
                r.denseBefore = atEnd - (r.continuesPeer ? 1 : 0);
            }
        }
        for (size_t i = runs.size(); i-- > 0;) {
            auto& r = runs[i];
            const int64_t end = r.base + r.rows;
            if (i + 1 < runs.size() && runs[i + 1].continuesPart) {
                const auto& n = runs[i + 1];
                r.partEnd = n.partFirstEnd < n.rows ? n.base + n.partFirstEnd : n.partEnd;
            } else {
                r.partEnd = end;
            }
            if (i + 1 < runs.size() && runs[i + 1].continuesPeer) {
                const auto& n = runs[i + 1];
                r.peerEnd = n.peerFirstEnd < n.rows ? n.base + n.peerFirstEnd : n.peerEnd;
            } else {
                r.peerEnd = end;
            }
        }
    }

    std::unique_ptr<cudf::table> loadCompute(size_t a, size_t b) const {
        std::vector<std::unique_ptr<cudf::table>> tables;
        std::vector<cudf::table_view> views;
        for (size_t i = a; i <= b; i++) {
            tables.push_back(runs[i].compute->toDevice());
            views.push_back(tables.back()->view());
        }
        return views.size() == 1 ? std::move(tables[0]) : cudf::concatenate(views, gpu::stream());
    }

    // The run holding row `position` (from the start of everything).
    size_t runOf(int64_t position) const {
        size_t lo = 0, hi = runs.size();
        while (hi - lo > 1) {
            const size_t mid = (lo + hi) / 2;
            if (runs[mid].base <= position) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    int computeColumn(const std::string& name) const {
        for (size_t i = 0; i < op.compute_.size(); i++) {
            if (op.compute_[i] == name) {
                return static_cast<int>(i);
            }
        }
        throw InternalException("window: no compute column " + name);
    }

    Piece pieceOf(const WindowFunctionSpec& spec, size_t run, int64_t lo, int64_t hi) {
        const auto key = std::make_tuple(spec.output, run, lo, hi);
        if (auto it = pieces.find(key); it != pieces.end()) {
            return it->second;
        }
        auto table = runs[run].compute->toDevice();
        auto column = table->view().column(computeColumn(spec.arg));
        auto part = cudf::slice(column, {static_cast<size_type>(lo), static_cast<size_type>(hi)}, gpu::stream())[0];
        Piece piece;
        piece.count = part.size() - part.null_count();
        const auto name = spec.aggregate->aggregate->name;
        if (piece.count > 0 && (name == "SUM" || name == "AVG") && spec.aggregate->children[0]->type.id() != TypeID::DOUBLE) {
            const cudf::data_type wide{cudf::type_id::DECIMAL128, part.type().scale()};
            auto casted = part.type() == wide ? std::make_unique<cudf::column>(part, gpu::stream()) : cudf::cast(part, wide, gpu::stream());
            auto sum = cudf::reduce(casted->view(), *cudf::make_sum_aggregation<cudf::reduce_aggregation>(), wide, gpu::stream());
            piece.exact = static_cast<cudf::fixed_point_scalar<numeric::decimal128>&>(*sum).value(gpu::stream());
        } else if (piece.count > 0 && (name == "SUM" || name == "AVG")) {
            auto sum = cudf::reduce(part, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(), F64, gpu::stream());
            piece.real = static_cast<cudf::numeric_scalar<double>&>(*sum).value(gpu::stream());
        } else if (piece.count > 0 && (name == "MIN" || name == "MAX")) {
            auto order = cudf::stable_sorted_order(cudf::table_view({part}), {name == "MIN" ? cudf::order::ASCENDING : cudf::order::DESCENDING},
                {name == "MIN" ? cudf::null_order::AFTER : cudf::null_order::BEFORE}, gpu::stream());
            auto one = cudf::slice(order->view(), {0, 1})[0];
            piece.value = std::shared_ptr<cudf::column>(std::move(gatherTable(cudf::table_view({part}), one)->release()[0]));
        }
        pieces.emplace(key, piece);
        return piece;
    }

    AggSeed aggregate(const WindowFunctionSpec& spec, int64_t lo, int64_t hi) override {
        AggSeed seed;
        const int64_t from = slabBase + lo, to = slabBase + hi;
        std::vector<std::shared_ptr<cudf::column>> values;
        for (size_t r = runOf(from); r < runs.size() && runs[r].base < to; r++) {
            const int64_t inLo = std::max<int64_t>(from - runs[r].base, 0);
            const int64_t inHi = std::min<int64_t>(to - runs[r].base, runs[r].rows);
            auto piece = pieceOf(spec, r, inLo, inHi);
            seed.count += piece.count;
            seed.exact += piece.exact;
            seed.real += piece.real;
            if (piece.value) {
                values.push_back(piece.value);
            }
        }
        if (!values.empty()) {
            std::vector<cudf::column_view> views;
            for (const auto& v : values) {
                views.push_back(v->view());
            }
            auto all = cudf::concatenate(views, gpu::stream());
            const bool isMin = spec.aggregate->aggregate->name == "MIN";
            auto order = cudf::stable_sorted_order(cudf::table_view({all->view()}), {isMin ? cudf::order::ASCENDING : cudf::order::DESCENDING},
                {isMin ? cudf::null_order::AFTER : cudf::null_order::BEFORE}, gpu::stream());
            auto one = cudf::slice(order->view(), {0, 1})[0];
            seed.value = std::move(gatherTable(cudf::table_view({all->view()}), one)->release()[0]);
        }
        return seed;
    }

    std::unique_ptr<cudf::column> valueAt(const std::string& column, int64_t position) override {
        const int64_t at = slabBase + position;
        const auto key = std::make_pair(column, at);
        auto it = fetched.find(key);
        if (it == fetched.end()) {
            const size_t r = runOf(at);
            auto table = runs[r].compute->toDevice();
            const auto index = static_cast<size_type>(at - runs[r].base);
            auto one = cudf::slice(table->view().select({computeColumn(column)}), {index, index + 1})[0];
            it = fetched.emplace(key, std::shared_ptr<cudf::column>(std::move(std::make_unique<cudf::table>(one, gpu::stream())->release()[0]))).first;
        }
        return std::make_unique<cudf::column>(it->second->view(), gpu::stream());
    }

    Chunk emitRun(size_t r) {
        size_t a = r, b = r;
        std::vector<std::unique_ptr<cudf::column>> results;
        std::unique_ptr<cudf::table> slab;
        size_type lo = 0, hi = 0;
        // Offsets known now: the runs they reach, at once.
        int64_t back = 0, forward = 0;
        auto reach = [&](const WindowCount& c, FrameBoundKind kind) {
            if (!c.column.empty()) {
                return;
            }
            if (kind == FrameBoundKind::PRECEDING) {
                back = std::max(back, c.constant);
            } else if (kind == FrameBoundKind::FOLLOWING) {
                forward = std::max(forward, c.constant);
            }
        };
        for (const auto& f : op.functions_) {
            if (f.func == WindowFunc::LAG) {
                reach(f.count, FrameBoundKind::PRECEDING);
            } else if (f.func == WindowFunc::LEAD) {
                reach(f.count, FrameBoundKind::FOLLOWING);
            } else if (!f.rangeFrame) {
                reach(f.start.count, f.start.kind);
                reach(f.end.count, f.end.kind);
            }
        }
        const auto& run = runs[r];
        const int64_t backTo = std::max(run.base - back, run.partStart);
        const int64_t forwardTo = std::min(run.base + run.rows + forward, run.partEnd);
        while (a > 0 && runs[a].base > backTo) {
            a--;
        }
        while (b + 1 < runs.size() && runs[b].base + runs[b].rows < forwardTo) {
            b++;
        }
        while (true) {
            size_t bytes = 0;
            for (size_t i = a; i <= b; i++) {
                bytes += runs[i].compute->bytes();
            }
            const size_t limit = gpu::memoryLimit();
            if (limit > 0 && bytes > limit / 2) {
                throw RuntimeException("A window frame reaches over " + std::to_string(bytes) +
                                       " bytes of rows: more than the device can hold. Raise the device memory limit or use a smaller frame.");
            }
            slab = loadCompute(a, b);
            SpanContext span;
            const auto& first = runs[a];
            const auto& last = runs[b];
            const int64_t slabEnd = last.base + last.rows;
            span.headRows = first.base - first.partStart;
            span.tailRows = last.partEnd - slabEnd;
            span.headPeerRows = first.base - first.peerStart;
            span.tailPeerRows = last.peerEnd - slabEnd;
            span.headDense = first.denseBefore;
            lo = static_cast<size_type>(run.base - first.base);
            hi = lo + run.rows;
            span.emitLo = lo;
            span.emitHi = hi;
            slabBase = first.base;
            Evaluation eval(slab->view(), op.compute_, op.partitionKeys_.size(), ascending,
                op.orderKeys_.empty() || op.orderKeys_[0].nullsLargest, span, this);
            bool left = false, right = false;
            for (const auto& f : op.functions_) {
                eval.needsMore(f, left, right);
            }
            left = left && a > 0;
            right = right && b + 1 < runs.size();
            if (!left && !right) {
                results = eval.run(op.functions_);
                break;
            }
            slab.reset();
            if (left) {
                a--;
            }
            if (right) {
                b++;
            }
        }
        const bool whole = lo == 0 && hi == slab->num_rows();
        auto cut = [&](const cudf::column_view& c) {
            return whole ? std::make_unique<cudf::column>(c, gpu::stream())
                         : std::make_unique<cudf::column>(cudf::slice(c, {lo, hi})[0], gpu::stream());
        };
        std::vector<std::unique_ptr<cudf::column>> columns(op.input_.size());
        for (size_t i = 0; i < computeIdx.size(); i++) {
            columns[static_cast<size_t>(computeIdx[i])] = cut(slab->view().column(static_cast<size_type>(i)));
        }
        slab.reset();
        std::vector<std::unique_ptr<cudf::column>> out;
        for (auto& c : results) {
            out.push_back(whole ? std::move(c) : cut(c->view()));
        }
        results.clear();
        if (run.payload) {
            auto payload = run.payload->toDevice()->release();
            for (size_t i = 0; i < payloadIdx.size(); i++) {
                columns[static_cast<size_t>(payloadIdx[i])] = std::move(payload[i]);
            }
        }
        for (auto& c : out) {
            columns.push_back(std::move(c));
        }
        return op.output(std::make_unique<cudf::table>(std::move(columns)));
    }

    std::optional<Chunk> next(ExecContext& ctx) {
        while (true) {
            ctx.checkInterrupt();
            if (nextRun < runs.size()) {
                return emitRun(nextRun++);
            }
            runs.clear();
            pieces.clear();
            fetched.clear();
            nextRun = 0;
            lastKeys.reset();
            if (++range >= ranges->size()) {
                return std::nullopt;
            }
            if (ranges->pieces(range).empty()) {
                continue;
            }
            if (partitionOnly && weightOf(ranges->pieces(range)) <= budget) {
                auto like = makeEmptyChunk(op.input_);
                std::vector<std::unique_ptr<cudf::column>> empty = like.table->release();
                empty.push_back(gpu::zeroColumn(I64, 0));
                cudf::table likeTable(std::move(empty));
                auto table = ranges->load(range, likeTable.view());
                ranges->clear(range);
                return op.computeWhole(std::move(table));
            }
            appendRuns(ranges->pieces(range), partitionOnly ? nullptr : std::move(sample));
            ranges->clear(range);
            deriveEdges();
        }
    }
};

Window::Window(OperatorPtr child, std::vector<std::string> partitionKeys, std::vector<SortKey> orderKeys,
    std::vector<WindowFunctionSpec> functions)
    : PhysicalOperator(children(std::move(child))), partitionKeys_(std::move(partitionKeys)), orderKeys_(std::move(orderKeys)),
      functions_(std::move(functions)) {
    input_ = this->child().schema();
    schema_ = input_;
    for (const auto& f : functions_) {
        schema_.add(f.output, f.type);
    }
    auto addCompute = [&](const std::string& name) {
        if (!name.empty() && std::find(compute_.begin(), compute_.end(), name) == compute_.end()) {
            input_.require(name);
            compute_.push_back(name);
        }
    };
    // Sort keys first, in order, also when one is both a partition and an order key.
    std::vector<std::string> keys = partitionKeys_;
    for (const auto& k : partitionKeys_) {
        input_.require(k);
    }
    for (const auto& k : orderKeys_) {
        input_.require(k.column);
        keys.push_back(k.column);
    }
    compute_ = keys;
    for (const auto& f : functions_) {
        addCompute(f.arg);
        addCompute(f.count.column);
        addCompute(f.defaultColumn);
        addCompute(f.start.count.column);
        addCompute(f.start.column);
        addCompute(f.end.count.column);
        addCompute(f.end.column);
        addCompute(f.rangeKey);
    }
    if (compute_.empty()) {
        compute_.push_back(input_.names.at(0)); // rows have to be somewhere
    }
    tieBreak_ = !orderKeys_.empty() && orderSensitive();
}

Window::~Window() = default;

void Window::openImpl(ExecContext& ctx) {
    PhysicalOperator::openImpl(ctx);
    collected_ = false;
    whole_.reset();
    spill_.reset();
    spilledCount_ = 0;
    spilledRuns_ = 0;
}

void Window::closeImpl() {
    whole_.reset();
    spill_.reset();
    PhysicalOperator::closeImpl();
}

void Window::collect(ExecContext& ctx) {
    const size_t budget = operatorBudget(ctx);
    const size_t work = workPerRow();
    std::vector<Chunk> pending;
    size_t bytes = 0;
    while (auto c = child().next(ctx)) {
        if (spill_) {
            spill_->addRaw(c->table->view());
            continue;
        }
        bytes += c->table->alloc_size() + static_cast<size_t>(c->numRows()) * work;
        pending.push_back(std::move(*c));
        if (bytes > budget) {
            spill_ = std::make_unique<Spill>(*this, budget);
            for (auto& p : pending) {
                spill_->addRaw(p.table->view());
                p.table.reset();
            }
            pending.clear();
        }
    }
    gpu::stream().sync(); // EE-20: this pipeline's sink is done
    if (spill_) {
        spill_->finishInput();
    } else if (!pending.empty()) {
        whole_ = std::move(concatChunks(pending, input_).table);
    }
}

std::optional<Chunk> Window::nextImpl(ExecContext& ctx) {
    if (!collected_) {
        collected_ = true;
        collect(ctx);
    }
    if (spill_) {
        return spill_->next(ctx);
    }
    if (!whole_ || whole_->num_rows() == 0) {
        return std::nullopt;
    }
    return computeWhole(std::move(whole_));
}

} // namespace creekdb::processor
