#include "storage/temporal_codec.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include "common/gpu.h"
#include "creekdb/exception.h"

namespace creekdb::storage {

namespace {

auto policy() {
    return rmm::exec_policy(cudf::get_default_stream());
}

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

template<typename T>
rmm::device_uvector<T> vec(size_t n) {
    return rmm::device_uvector<T>(n, cudf::get_default_stream(), mr());
}

__host__ __device__ inline uint8_t bitsOf(uint64_t v) {
    uint8_t n = 0;
    while (v != 0) {
        n++;
        v >>= 1;
    }
    return n;
}

__host__ __device__ inline uint64_t zigzag(int64_t d) {
    return (static_cast<uint64_t>(d) << 1) ^ static_cast<uint64_t>(d >> 63);
}

__host__ __device__ inline int64_t unzigzag(uint64_t z) {
    return static_cast<int64_t>(z >> 1) ^ -static_cast<int64_t>(z & 1);
}

// `n` values of `width` bits (0..64) into a buffer of 64-bit words.
rmm::device_buffer packBits(const uint64_t* values, int64_t n, uint8_t width) {
    const int64_t bits = n * width;
    const size_t words = static_cast<size_t>((bits + 63) / 64);
    rmm::device_buffer out(words * sizeof(uint64_t), cudf::get_default_stream(), mr());
    if (words == 0) {
        return out;
    }
    auto* w = static_cast<uint64_t*>(out.data());
    thrust::fill_n(policy(), w, words, uint64_t{0});
    const uint64_t mask = width == 64 ? ~uint64_t{0} : (uint64_t{1} << width) - 1;
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const int64_t at = i * width;
        const int64_t word = at / 64;
        const int shift = static_cast<int>(at % 64);
        const uint64_t v = values[i] & mask;
        atomicOr(reinterpret_cast<unsigned long long*>(w + word), static_cast<unsigned long long>(v << shift));
        if (shift != 0 && shift + width > 64) {
            atomicOr(reinterpret_cast<unsigned long long*>(w + word + 1), static_cast<unsigned long long>(v >> (64 - shift)));
        }
    });
    gpu::stream().sync();
    return out;
}

__host__ __device__ inline uint64_t readBits(const uint64_t* w, int64_t i, uint8_t width) {
    if (width == 0) {
        return 0;
    }
    const int64_t at = i * width;
    const int64_t word = at / 64;
    const int shift = static_cast<int>(at % 64);
    uint64_t v = w[word] >> shift;
    if (shift != 0 && shift + width > 64) {
        v |= w[word + 1] << (64 - shift);
    }
    return width == 64 ? v : v & ((uint64_t{1} << width) - 1);
}

template<typename T>
uint8_t widthOf(const T* values, int64_t n) {
    if (n == 0) {
        return 0;
    }
    const uint64_t most = thrust::reduce(policy(), values, values + n, uint64_t{0},
        [] __device__(uint64_t a, uint64_t b) -> uint64_t { return a > b ? a : b; });
    return bitsOf(most);
}

} // namespace

std::unique_ptr<DeltaColumn> encodeTimeDelta(const cudf::column_view& column) {
    const auto id = column.type().id();
    const bool wide = id == cudf::type_id::INT64 || id == cudf::type_id::TIMESTAMP_SECONDS ||
                      id == cudf::type_id::TIMESTAMP_MILLISECONDS || id == cudf::type_id::TIMESTAMP_MICROSECONDS ||
                      id == cudf::type_id::TIMESTAMP_NANOSECONDS;
    const bool narrow = id == cudf::type_id::INT32 || id == cudf::type_id::TIMESTAMP_DAYS;
    if (!wide && !narrow) {
        return nullptr;
    }
    const int64_t n = column.size();
    auto result = std::make_unique<DeltaColumn>();
    result->type = column.type();
    result->size = column.size();
    if (n == 0) {
        return result;
    }
    // Values as int64, a NULL standing at the value before it.
    auto values = vec<int64_t>(static_cast<size_t>(n));
    int64_t* v = values.data();
    const char* head = static_cast<const char*>(column.head());
    const auto offset = column.offset();
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        v[i] = wide ? reinterpret_cast<const int64_t*>(head)[offset + i] : reinterpret_cast<const int32_t*>(head)[offset + i];
    });
    auto codes = vec<uint64_t>(static_cast<size_t>(n));
    uint64_t* c = codes.data();
    const cudf::bitmask_type* nulls = column.nullable() ? column.null_mask() : nullptr;
    // Differences run from the first valid value, so its size costs no bits.
    int64_t first = 0;
    {
        const int64_t firstIndex = thrust::reduce(policy(), thrust::counting_iterator<int64_t>(0),
            thrust::counting_iterator<int64_t>(n), n, [=] __device__(int64_t a, int64_t b) -> int64_t {
                // Both may be row numbers or an already reduced minimum of valid rows.
                const bool validA = a < n && (!nulls || cudf::bit_is_set(nulls, offset + static_cast<cudf::size_type>(a)));
                const bool validB = b < n && (!nulls || cudf::bit_is_set(nulls, offset + static_cast<cudf::size_type>(b)));
                if (validA && validB) {
                    return a < b ? a : b;
                }
                return validA ? a : validB ? b : n;
            });
        if (firstIndex < n) {
            GG_CUDA_CHECK(cudaMemcpy(&first, v + firstIndex, sizeof(first), cudaMemcpyDeviceToHost));
        }
    }
    const int64_t base = first;
    // The value before each row, skipping NULLs: a scan over (valid position).
    auto previous = vec<int64_t>(static_cast<size_t>(n));
    int64_t* prev = previous.data();
    {
        auto lastValid = vec<int64_t>(static_cast<size_t>(n));
        int64_t* lv = lastValid.data();
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
            lv[i] = !nulls || cudf::bit_is_set(nulls, offset + static_cast<cudf::size_type>(i)) ? i : -1;
        });
        thrust::inclusive_scan(policy(), lv, lv + n, lv, [] __device__(int64_t a, int64_t b) -> int64_t { return a > b ? a : b; });
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
            prev[i] = i == 0 || lv[i - 1] < 0 ? base : v[lv[i - 1]];
        });
    }
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const bool valid = !nulls || cudf::bit_is_set(nulls, offset + static_cast<cudf::size_type>(i));
        // Differences wrap in 64 bits; they come back exactly.
        c[i] = valid ? zigzag(static_cast<int64_t>(static_cast<uint64_t>(v[i]) - static_cast<uint64_t>(prev[i]))) + 1 : 0;
    });
    // A difference of exactly -2^63 is the largest zigzag code, and the + 1 above wraps it to 0, the
    // code of NULL. Such a column stays with BITPACK.
    const auto wrapped = thrust::count_if(policy(), thrust::counting_iterator<int64_t>(0),
        thrust::counting_iterator<int64_t>(n), [=] __device__(int64_t i) {
            return c[i] == 0 && (!nulls || cudf::bit_is_set(nulls, offset + static_cast<cudf::size_type>(i)));
        });
    if (wrapped > 0) {
        return nullptr;
    }
    result->first = first;
    result->width = widthOf(c, n);
    result->packed = packBits(c, n, result->width);
    return result;
}

std::unique_ptr<cudf::column> decodeTimeDelta(const DeltaColumn& e) {
    return decodeTimeDelta(e.type, e.size, e.width, e.first, e.packed.data());
}

std::unique_ptr<cudf::column> decodeTimeDelta(cudf::data_type type, cudf::size_type size, uint8_t encodedWidth, int64_t first,
    const void* packed) {
    const int64_t n = size;
    const auto id = type.id();
    const bool wide = id != cudf::type_id::INT32 && id != cudf::type_id::TIMESTAMP_DAYS;
    auto out = cudf::make_fixed_width_column(type, size, cudf::mask_state::UNALLOCATED, gpu::stream(), mr());
    if (n == 0) {
        return out;
    }
    auto diffs = vec<int64_t>(static_cast<size_t>(n));
    int64_t* d = diffs.data();
    auto validity = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8}, size, cudf::mask_state::UNALLOCATED,
        gpu::stream(), mr());
    auto* ok = validity->mutable_view().data<bool>();
    const auto* w = static_cast<const uint64_t*>(packed);
    const uint8_t width = encodedWidth;
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        const uint64_t code = readBits(w, i, width);
        ok[i] = code != 0;
        d[i] = code == 0 ? 0 : unzigzag(code - 1);
    });
    if (true) {
        // The running sum starts at the first valid value.
        const uint64_t start = static_cast<uint64_t>(first);
        thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), int64_t{1},
            [=] __device__(int64_t) { d[0] = static_cast<int64_t>(static_cast<uint64_t>(d[0]) + start); });
    }
    thrust::inclusive_scan(policy(), d, d + n, d, [] __device__(int64_t a, int64_t b) -> int64_t {
        return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
    });
    auto mv = out->mutable_view();
    char* head = static_cast<char*>(const_cast<void*>(static_cast<const void*>(mv.head())));
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), n, [=] __device__(int64_t i) {
        if (wide) {
            reinterpret_cast<int64_t*>(head)[i] = d[i];
        } else {
            reinterpret_cast<int32_t*>(head)[i] = static_cast<int32_t>(d[i]);
        }
    });
    auto [mask, nullCount] = cudf::bools_to_mask(validity->view(), gpu::stream(), mr());
    if (nullCount > 0) {
        out->set_null_mask(std::move(*mask), nullCount);
    }
    return out;
}

std::unique_ptr<CompressedTemporalCsr> compressTemporalCsr(const temporal::TemporalCsr& csr) {
    const auto view = csr.view();
    const int32_t n = view.numVertices;
    const int64_t m = view.numEdges;
    auto c = std::make_unique<CompressedTemporalCsr>();
    c->numVertices = n;
    c->numEdges = m;
    c->weighted = view.w != nullptr;
    // New order: by falling degree, stable.
    auto degrees = vec<uint64_t>(static_cast<size_t>(n));
    auto keys = vec<int64_t>(static_cast<size_t>(n));
    rmm::device_buffer orderBuffer(static_cast<size_t>(n) * sizeof(int32_t), cudf::get_default_stream(), mr());
    auto* order = static_cast<int32_t*>(orderBuffer.data());
    uint64_t* deg = degrees.data();
    int64_t* key = keys.data();
    const auto csrView = view;
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), n, [=] __device__(int32_t v) {
        key[v] = -(csrView.rowPtr[v + 1] - csrView.rowPtr[v]);
        order[v] = v;
    });
    thrust::stable_sort_by_key(policy(), key, key + n, order);
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), n,
        [=] __device__(int32_t x) { deg[x] = static_cast<uint64_t>(-key[x]); });
    auto newRow = vec<int64_t>(static_cast<size_t>(n));
    int64_t* row = newRow.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), n,
        [=] __device__(int32_t x) { row[x] = -key[x]; });
    thrust::exclusive_scan(policy(), row, row + n, row, int64_t{0});
    // Edges in the new order.
    auto nbrNew = vec<uint64_t>(static_cast<size_t>(m));
    auto diffNew = vec<uint64_t>(static_cast<size_t>(m));
    auto eidNew = vec<int64_t>(static_cast<size_t>(m));
    uint64_t* nn = nbrNew.data();
    uint64_t* dn = diffNew.data();
    int64_t* en = eidNew.data();
    rmm::device_buffer firstBuffer(static_cast<size_t>(n) * sizeof(int64_t), cudf::get_default_stream(), mr());
    auto* first = static_cast<int64_t*>(firstBuffer.data());
    rmm::device_buffer weightBuffer(c->weighted ? static_cast<size_t>(m) * sizeof(float) : 0, cudf::get_default_stream(), mr());
    auto* wn = c->weighted ? static_cast<float*>(weightBuffer.data()) : nullptr;
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), n, [=] __device__(int32_t x) {
        const int32_t v = order[x];
        const int64_t b = csrView.rowPtr[v];
        const int64_t e = csrView.rowPtr[v + 1];
        first[x] = b < e ? csrView.ts[b] : 0;
        for (int64_t i = b; i < e; i++) {
            const int64_t to = row[x] + (i - b);
            nn[to] = static_cast<uint64_t>(csrView.nbr[i]);
            dn[to] = i == b ? 0 : static_cast<uint64_t>(csrView.ts[i]) - static_cast<uint64_t>(csrView.ts[i - 1]);
            en[to] = csrView.eid[i];
            if (wn) {
                wn[to] = csrView.w[i];
            }
        }
    });
    int64_t eidBase = INT64_MAX;
    if (m > 0) {
        eidBase = thrust::reduce(policy(), en, en + m, INT64_MAX,
            [] __device__(int64_t a, int64_t b) -> int64_t { return a < b ? a : b; });
    }
    auto eidOff = vec<uint64_t>(static_cast<size_t>(m));
    uint64_t* eo = eidOff.data();
    const int64_t base = eidBase;
    thrust::for_each_n(policy(), thrust::counting_iterator<int64_t>(0), m,
        [=] __device__(int64_t i) { eo[i] = static_cast<uint64_t>(en[i]) - static_cast<uint64_t>(base); });
    c->eidBase = m > 0 ? eidBase : 0;
    c->degreeWidth = widthOf(deg, n);
    c->nbrWidth = widthOf(nn, m);
    c->timeWidth = widthOf(dn, m);
    c->eidWidth = widthOf(eo, m);
    c->degrees = packBits(deg, n, c->degreeWidth);
    c->nbr = packBits(nn, m, c->nbrWidth);
    c->time = packBits(dn, m, c->timeWidth);
    c->eid = packBits(eo, m, c->eidWidth);
    c->order = std::move(orderBuffer);
    c->firstTime = std::move(firstBuffer);
    c->weights = std::move(weightBuffer);
    gpu::stream().sync();
    return c;
}

temporal::TemporalCsr decompressTemporalCsr(const CompressedTemporalCsr& c) {
    temporal::TemporalCsr out(c.numVertices, c.numEdges, c.weighted);
    const int32_t n = c.numVertices;
    const int64_t m = c.numEdges;
    const auto* order = static_cast<const int32_t*>(c.order.data());
    const auto* first = static_cast<const int64_t*>(c.firstTime.data());
    const auto* degW = static_cast<const uint64_t*>(c.degrees.data());
    const auto* nbrW = static_cast<const uint64_t*>(c.nbr.data());
    const auto* timeW = static_cast<const uint64_t*>(c.time.data());
    const auto* eidW = static_cast<const uint64_t*>(c.eid.data());
    const auto* weights = static_cast<const float*>(c.weights.data());
    const uint8_t dw = c.degreeWidth, nw = c.nbrWidth, tw = c.timeWidth, ew = c.eidWidth;
    const int64_t eidBase = c.eidBase;
    // Where each vertex's segment sits in the packed (new) order, and in the original.
    auto packedRow = vec<int64_t>(static_cast<size_t>(n));
    int64_t* pr = packedRow.data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), n,
        [=] __device__(int32_t x) { pr[x] = static_cast<int64_t>(readBits(degW, x, dw)); });
    thrust::exclusive_scan(policy(), pr, pr + n, pr, int64_t{0});
    int64_t* rowPtr = out.rowPtr().data();
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), n,
        [=] __device__(int32_t x) { rowPtr[order[x]] = static_cast<int64_t>(readBits(degW, x, dw)); });
    thrust::exclusive_scan(policy(), rowPtr, rowPtr + n, rowPtr, int64_t{0});
    const int32_t last = n;
    thrust::fill_n(policy(), rowPtr + last, 1, m);
    int32_t* nbr = out.nbr().data();
    int64_t* ts = out.ts().data();
    int64_t* eid = out.eid().data();
    float* w = c.weighted ? out.w().data() : nullptr;
    thrust::for_each_n(policy(), thrust::counting_iterator<int32_t>(0), n, [=] __device__(int32_t x) {
        const int32_t v = order[x];
        const int64_t to = rowPtr[v];
        const int64_t degree = static_cast<int64_t>(readBits(degW, x, dw));
        uint64_t running = static_cast<uint64_t>(first[x]);
        for (int64_t k = 0; k < degree; k++) {
            const int64_t at = pr[x] + k;
            nbr[to + k] = static_cast<int32_t>(readBits(nbrW, at, nw));
            running += readBits(timeW, at, tw);
            ts[to + k] = static_cast<int64_t>(running);
            eid[to + k] = static_cast<int64_t>(static_cast<uint64_t>(eidBase) + readBits(eidW, at, ew));
            if (w) {
                w[to + k] = weights[at];
            }
        }
    });
    gpu::stream().sync();
    return out;
}

} // namespace creekdb::storage
