// FN-BLB (OCTET_LENGTH, ENCODE, DECODE), FN-UID (GEN_RANDOM_UUID), FN-HSH (MD5, SHA256, HASH).
//
// HASH reproduces the reference's 64-bit hash bit for bit (derived from its outputs):
//   mix(x)    = x ^= x >> 32; x *= 0xd6e8feb86659fd93; x ^= x >> 32; x *= 0xd6e8feb86659fd93;
//               x ^= x >> 32
//   combine(a, b) = (a * 0xbf58476d1ce4e5b9) ^ b
//   NULL -> UINT64_MAX; integers (sign-extended) / DATE / TIMESTAMP / DECIMAL -> mix(value);
//   FLOAT / DOUBLE -> mix(bits); 128-bit -> mix(lo) ^ mix(hi); UUID -> 128-bit with the top bit
//   flipped; STRING / BLOB -> mix of the first 8-byte little-endian chunk, then
//   combine(h, mix(chunk)) for the following full chunks and for the (possibly empty) tail;
//   INTERNAL_ID -> mix(table) ^ mix(offset); NODE / REL -> hash of _ID;
//   LIST -> h = UINT64_MAX, h = combine(h, hash(e)) per element;
//   STRUCT -> h = hash(f0), h = combine(hash(fi), h); INTERVAL -> STRUCT(micros, days, months).

#include <cudf/column/column_factories.hpp>
#include <cudf/hashing.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <rmm/device_uvector.hpp>

#include "common/cudf_types.h"
#include "expression/detail/eval_internal.h"
#include "expression/detail/kernels.cuh"
#include "expression/detail/lists.cuh"
#include "expression/detail/strings.cuh"
#include "expression/functions/builtin.h"
#include "expression/value_conversion.h"
#include "creekdb/exception.h"
#include "temporal/counter_rng.h"

namespace creekdb {

namespace {

constexpr uint64_t NULL_HASH = ~uint64_t{0};

GG_HD uint64_t mix(uint64_t x) {
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ull;
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ull;
    x ^= x >> 32;
    return x;
}

GG_HD uint64_t combine(uint64_t a, uint64_t b) {
    return (a * 0xbf58476d1ce4e5b9ull) ^ b;
}

__device__ uint64_t hashBytes(const char* p, int n) {
    auto chunk = [&](int begin, int len) {
        uint64_t v = 0;
        for (int k = len - 1; k >= 0; k--) {
            v = (v << 8) | static_cast<unsigned char>(p[begin + k]);
        }
        return v;
    };
    const int full = n / 8;
    if (full == 0) {
        return mix(chunk(0, n));
    }
    uint64_t h = mix(chunk(0, 8));
    for (int i = 1; i < full; i++) {
        h = combine(h, mix(chunk(8 * i, 8)));
    }
    return combine(h, mix(chunk(8 * full, n - 8 * full)));
}

using Hashes = rmm::device_uvector<uint64_t>;

Hashes hashColumn(cudf::column_view v, const LogicalType& type);

template<typename T>
Hashes hashFixed(cudf::column_view v, int kind) {
    const auto n = v.size();
    Hashes out(n, gpu::stream(), gpu::memoryResource());
    auto in = kernels::inColumn<T>(v);
    auto* o = out.data();
    kernels::forEach(n, [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        const int k = kind;
        if (!in.valid(row)) {
            o[i] = NULL_HASH;
            return;
        }
        const T x = in[row];
        if constexpr (std::is_same_v<T, float>) {
            const float f = x == 0.0f ? 0.0f : x;
            uint32_t bits;
            memcpy(&bits, &f, 4);
            o[i] = mix(bits);
        } else if constexpr (std::is_same_v<T, double>) {
            const double d = x == 0.0 ? 0.0 : x;
            uint64_t bits;
            memcpy(&bits, &d, 8);
            o[i] = mix(bits);
        } else if constexpr (std::is_same_v<T, __int128>) {
            unsigned __int128 u = static_cast<unsigned __int128>(x);
            if (k == 1) {
                u ^= static_cast<unsigned __int128>(1) << 127;
            }
            o[i] = mix(static_cast<uint64_t>(u)) ^ mix(static_cast<uint64_t>(u >> 64));
        } else if constexpr (std::is_same_v<T, bool>) {
            o[i] = mix(x ? 1 : 0);
        } else if constexpr (std::is_signed_v<T>) {
            if (k == 2) { // internal id
                const auto u = static_cast<uint64_t>(x);
                o[i] = mix(u >> 48) ^ mix(u & ((uint64_t{1} << 48) - 1));
            } else {
                o[i] = mix(static_cast<uint64_t>(static_cast<int64_t>(x)));
            }
        } else {
            o[i] = mix(static_cast<uint64_t>(x));
        }
    });
    return out;
}

Hashes hashStrings(cudf::column_view v) {
    const auto n = v.size();
    Hashes out(n, gpu::stream(), gpu::memoryResource());
    auto in = kernels::strColumn(v);
    auto* o = out.data();
    kernels::forEach(n, [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        if (!in.valid(row)) {
            o[i] = NULL_HASH;
            return;
        }
        const auto s = in[row];
        o[i] = hashBytes(s.data(), s.size_bytes());
    });
    return out;
}

// UUID text -> the 128-bit value it denotes, hashed like the reference's UUID storage.
Hashes hashUuids(cudf::column_view v) {
    const auto n = v.size();
    Hashes out(n, gpu::stream(), gpu::memoryResource());
    auto in = kernels::strColumn(v);
    auto* o = out.data();
    kernels::forEach(n, [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        if (!in.valid(row)) {
            o[i] = NULL_HASH;
            return;
        }
        const auto s = in[row];
        unsigned __int128 u = 0;
        for (int k = 0; k < s.size_bytes(); k++) {
            const char c = s.data()[k];
            int d = c >= '0' && c <= '9' ? c - '0' : (c >= 'a' && c <= 'f' ? c - 'a' + 10 : (c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1));
            if (d >= 0) {
                u = (u << 4) | static_cast<unsigned>(d);
            }
        }
        u ^= static_cast<unsigned __int128>(1) << 127;
        o[i] = mix(static_cast<uint64_t>(u)) ^ mix(static_cast<uint64_t>(u >> 64));
    });
    return out;
}

// UINT128 (STRUCT(hi, lo)): mix(lo) ^ mix(hi), like the 128-bit integers.
Hashes hashUint128(cudf::column_view v) {
    const auto n = v.size();
    Hashes out(n, gpu::stream(), gpu::memoryResource());
    auto* o = out.data();
    auto parent = kernels::inColumn<int8_t>(v);
    parent.data = nullptr;
    cudf::structs_column_view s(v);
    auto hi = kernels::inColumn<uint64_t>(s.get_sliced_child(0, gpu::stream()));
    auto lo = kernels::inColumn<uint64_t>(s.get_sliced_child(1, gpu::stream()));
    kernels::forEach(n, [=] __device__(int64_t i) {
        const auto r = static_cast<cudf::size_type>(i);
        o[i] = parent.valid(r) ? mix(lo[r]) ^ mix(hi[r]) : NULL_HASH;
    });
    return out;
}

Hashes hashStruct(cudf::column_view v, const std::vector<LogicalType>& childTypes,
    const std::vector<int>& order) {
    const auto n = v.size();
    Hashes acc(n, gpu::stream(), gpu::memoryResource());
    auto* a = acc.data();
    cudf::structs_column_view s(v);
    bool first = true;
    for (int f : order) {
        auto h = hashColumn(s.get_sliced_child(f, gpu::stream()), childTypes[f]);
        auto* c = h.data();
        const bool init = first;
        kernels::forEach(n, [=] __device__(int64_t i) { a[i] = init ? c[i] : combine(c[i], a[i]); });
        first = false;
    }
    if (first) {
        kernels::forEach(n, [=] __device__(int64_t i) { a[i] = NULL_HASH; });
    }
    auto parent = kernels::inColumn<int8_t>(v);
    parent.data = nullptr;
    kernels::forEach(n, [=] __device__(int64_t i) {
        if (!parent.valid(static_cast<cudf::size_type>(i))) {
            a[i] = NULL_HASH;
        }
    });
    return acc;
}

Hashes hashList(cudf::column_view v, const LogicalType& element) {
    const auto n = v.size();
    auto elements = hashColumn(kernels::listElements(v), element);
    Hashes out(n, gpu::stream(), gpu::memoryResource());
    auto* o = out.data();
    const auto* e = elements.data();
    const int32_t* off = kernels::listOffsets(v);
    auto parent = kernels::inColumn<int8_t>(v);
    parent.data = nullptr;
    kernels::forEach(n, [=] __device__(int64_t i) {
        uint64_t h = NULL_HASH;
        if (parent.valid(static_cast<cudf::size_type>(i))) {
            for (int32_t j = off[i]; j < off[i + 1]; j++) {
                h = combine(h, e[j - off[0]]);
            }
        }
        o[i] = h;
    });
    return out;
}

Hashes hashColumn(cudf::column_view v, const LogicalType& type) {
    switch (type.id()) {
    case TypeID::BOOL: return hashFixed<bool>(v, 0);
    case TypeID::INT8: return hashFixed<int8_t>(v, 0);
    case TypeID::INT16: return hashFixed<int16_t>(v, 0);
    case TypeID::INT32: return hashFixed<int32_t>(v, 0);
    case TypeID::INT64:
    case TypeID::TIMESTAMP:
    case TypeID::TIMESTAMP_SEC:
    case TypeID::TIMESTAMP_MS:
    case TypeID::TIMESTAMP_NS:
    case TypeID::TIMESTAMP_TZ: return hashFixed<int64_t>(v, 0);
    case TypeID::INT128: return hashFixed<__int128>(v, 0);
    case TypeID::UINT128: return hashUint128(v);
    case TypeID::DATE: return hashFixed<int32_t>(v, 0);
    case TypeID::UINT8: return hashFixed<uint8_t>(v, 0);
    case TypeID::UINT16: return hashFixed<uint16_t>(v, 0);
    case TypeID::UINT32: return hashFixed<uint32_t>(v, 0);
    case TypeID::UINT64: return hashFixed<uint64_t>(v, 0);
    case TypeID::FLOAT: return hashFixed<float>(v, 0);
    case TypeID::DOUBLE: return hashFixed<double>(v, 0);
    case TypeID::INTERNAL_ID: return hashFixed<int64_t>(v, 2);
    case TypeID::DECIMAL:
        if (type.precision() <= 9) {
            return hashFixed<int32_t>(v, 0);
        }
        if (type.precision() <= 18) {
            return hashFixed<int64_t>(v, 0);
        }
        return hashFixed<__int128>(v, 0);
    case TypeID::JSON:
    case TypeID::STRING:
    case TypeID::BLOB: return hashStrings(v);
    case TypeID::UUID: return hashUuids(v);
    case TypeID::LIST:
    case TypeID::ARRAY:
    case TypeID::MAP: return hashList(v, type.childType());
    case TypeID::INTERVAL: return hashStruct(v, structChildTypes(type), {2, 1, 0});
    case TypeID::NODE:
    case TypeID::REL: {
        // Hash of the internal id, NULL_HASH for a NULL node.
        const int idField = type.id() == TypeID::NODE ? 0 : 2;
        auto childTypes = structChildTypes(type);
        return hashStruct(v, childTypes, {idField});
    }
    case TypeID::STRUCT:
    case TypeID::PERIOD:
    case TypeID::PATH:
    case TypeID::UNION: {
        auto childTypes = structChildTypes(type);
        std::vector<int> order;
        for (size_t i = 0; i < childTypes.size(); i++) {
            order.push_back(static_cast<int>(i));
        }
        return hashStruct(v, childTypes, order);
    }
    case TypeID::ANY: {
        Hashes out(v.size(), gpu::stream(), gpu::memoryResource());
        auto* o = out.data();
        kernels::forEach(v.size(), [=] __device__(int64_t i) { o[i] = NULL_HASH; });
        return out;
    }
    }
    throw InternalException("HASH: unsupported type " + type.toString());
}

std::unique_ptr<cudf::column> hashFn(std::vector<Operand>& args, const ExecContext& ec) {
    auto h = hashColumn(args[0].materialize(ec.numRows), args[0].type());
    const auto n = static_cast<cudf::size_type>(h.size());
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::UINT64}, n, h.release(),
        rmm::device_buffer{}, 0);
}

template<bool SHA>
std::unique_ptr<cudf::column> digest(std::vector<Operand>& args, const ExecContext& ec) {
    auto v = args[0].materialize(ec.numRows);
    auto result = SHA ? cudf::hashing::sha256(cudf::table_view({v}), gpu::stream(), gpu::memoryResource())
                      : cudf::hashing::md5(cudf::table_view({v}), gpu::stream(), gpu::memoryResource());
    mergeNulls(result, {v});
    return result;
}

std::unique_ptr<cudf::column> octetLength(std::vector<Operand>& args, const ExecContext& ec) {
    auto s = kernels::strArg(args[0]);
    auto in = s.in;
    return kernels::map<int64_t>(cudf::data_type{cudf::type_id::INT64}, ec.numRows,
        [=] __device__(cudf::size_type i, int64_t& out) {
            if (!in.valid(i)) {
                return false;
            }
            out = in[i].size_bytes();
            return true;
        });
}

// DECODE(BLOB) -> STRING: the bytes must be valid UTF-8.
std::unique_ptr<cudf::column> decode(std::vector<Operand>& args, const ExecContext& ec) {
    auto s = kernels::strArg(args[0]);
    auto in = s.in;
    kernels::ErrorFlag flag;
    auto err = flag.ref();
    kernels::forEach(ec.numRows, [=] __device__(int64_t i) {
        const auto row = static_cast<cudf::size_type>(i);
        if (!in.valid(row)) {
            return;
        }
        const auto str = in[row];
        const auto* p = reinterpret_cast<const unsigned char*>(str.data());
        const int n = str.size_bytes();
        for (int k = 0; k < n;) {
            const unsigned char c = p[k];
            int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            if (len == 0 || k + len > n) {
                err.raise(i);
                return;
            }
            for (int j = 1; j < len; j++) {
                if ((p[k + j] >> 6) != 2) {
                    err.raise(i);
                    return;
                }
            }
            k += len;
        }
    });
    if (flag.check()) {
        throw RuntimeException("Failure in decode: could not convert blob to UTF8 string, the blob "
                               "contained invalid UTF8 characters");
    }
    return args[0].release(ec.numRows);
}

struct UuidBindData : FunctionBindData {
    int64_t callSite;
};


// Version 4 UUIDs from the counter RNG (guide/01 §9): two 64-bit draws per row.
struct UuidWriter {
    int64_t seed, rowOffset, callSite;
    kernels::In<int64_t> q;
    __device__ int length(cudf::size_type) const { return 36; }
    __device__ void write(cudf::size_type i, char* out) const {
        uint64_t hi = temporal::counterHash(seed, q[i], rowOffset + i, callSite, 0);
        uint64_t lo = temporal::counterHash(seed, q[i], rowOffset + i, callSite, 1);
        hi = (hi & ~0xF000ull) | 0x4000ull;                         // version 4
        lo = (lo & 0x3FFFFFFFFFFFFFFFull) | 0x8000000000000000ull;  // variant 10
        constexpr char hex[] = "0123456789abcdef";
        int k = 0;
        for (int j = 0; j < 32; j++) {
            if (j == 8 || j == 12 || j == 16 || j == 20) {
                out[k++] = '-';
            }
            const uint64_t word = j < 16 ? hi : lo;
            const int shift = 60 - 4 * (j % 16);
            out[k++] = hex[(word >> shift) & 15];
        }
    }
};

std::unique_ptr<cudf::column> genRandomUuid(std::vector<Operand>&, const ExecContext& ec) {
    UuidWriter w;
    w.seed = static_cast<int64_t>(ec.eval.rngSeed);
    w.rowOffset = ec.eval.rowOffset;
    w.callSite = ec.call.bindData ? ec.bindData<UuidBindData>().callSite : 0;
    w.q = kernels::inConstant<int64_t>(true, 0);
    if (ec.eval.queryColumn >= 0) {
        w.q = kernels::inColumn<int64_t>(ec.input.columns.at(ec.eval.queryColumn));
    }
    return kernels::makeStrings(ec.numRows, w);
}

} // namespace

void registerBlobFunctions(FunctionRegistry& r) {
    r.addScalar(makeFunction("OCTET_LENGTH", {TypeID::BLOB}, TypeID::INT64, octetLength));
    r.addScalar(makeFunction("ENCODE", {TypeID::STRING}, TypeID::BLOB,
        [](std::vector<Operand>& args, const ExecContext& ec) { return args[0].release(ec.numRows); }));
    r.addScalar(makeFunction("DECODE", {TypeID::BLOB}, TypeID::STRING, decode, FN_MAY_THROW));

    ScalarFunction uuid = makeFunction("GEN_RANDOM_UUID", {}, TypeID::UUID, genRandomUuid, FN_VOLATILE);
    uuid.bind = [](const std::vector<ExprPtr>&) {
        auto data = std::make_shared<UuidBindData>();
        data->callSite = creekdb::nextCallSite() + (int64_t{1} << 40);
        return BindResult{{}, LogicalType(TypeID::UUID), data};
    };
    r.addScalar(uuid);

    r.addScalar(makeFunction("MD5", {TypeID::STRING}, TypeID::STRING, digest<false>));
    r.addScalar(makeFunction("SHA256", {TypeID::STRING}, TypeID::STRING, digest<true>));
    ScalarFunction hash;
    hash.name = "HASH";
    hash.params = {TypeID::ANY};
    hash.flags = FN_SPECIAL_NULLS;
    hash.bind = [](const std::vector<ExprPtr>& args) {
        return BindResult{{args[0]->type}, LogicalType(TypeID::UINT64), nullptr};
    };
    hash.exec = hashFn;
    r.addScalar(hash);
}

} // namespace creekdb
