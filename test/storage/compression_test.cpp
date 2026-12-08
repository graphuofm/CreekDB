#include <cstring>
#include <limits>
#include <random>

#include <cudf/copying.hpp>
#include <gtest/gtest.h>

#include "common/gpu.h"
#include "storage/compression.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::storage;
using namespace creekdb::storage::test;

namespace {

// Encodes, decodes and compares row by row; returns the compression ratio (0 when not encoded).
double roundTrip(const std::vector<Value>& values, const LogicalType& type, bool slice = false) {
    initGpu();
    auto col = valuesToColumn(values, type);
    cudf::column_view view = col->view();
    if (slice) {
        view = cudf::slice(view, {7, view.size() - 3})[0];
    }
    auto c = compressColumn(view);
    if (!c) {
        return 0;
    }
    auto back = decompressColumn(*c);
    EXPECT_EQ(back->type(), view.type());
    EXPECT_EQ(columnToValues(back->view(), type), columnToValues(view, type)) << type.toString();
    EXPECT_EQ(back->null_count(), view.null_count());
    auto plain = std::make_unique<cudf::column>(view)->alloc_size();
    return static_cast<double>(plain) / static_cast<double>(c->bytes());
}

} // namespace

TEST(CompressionTest, IntegersBitPacked) {
    std::mt19937 rng(3);
    std::vector<Value> v;
    for (int i = 0; i < 5000; i++) {
        v.push_back(i % 17 == 0 ? Value::null(TypeID::INT64) : i64(1000000 + rng() % 1000));
    }
    EXPECT_GT(roundTrip(v, TypeID::INT64), 4.0); // 10 bits instead of 64
    EXPECT_GT(roundTrip(v, TypeID::INT64, true), 4.0);
    std::vector<Value> neg;
    for (int i = 0; i < 4000; i++) {
        neg.push_back(i64(-static_cast<int64_t>(rng() % 300) - 5));
    }
    EXPECT_GT(roundTrip(neg, TypeID::INT64), 4.0);
    std::vector<Value> constant(3000, i64(42));
    EXPECT_GT(roundTrip(constant, TypeID::INT64), 20.0); // width 0
    std::vector<Value> wide;
    for (int i = 0; i < 3000; i++) {
        wide.push_back(i64(static_cast<int64_t>(rng()) << 32 | rng()));
    }
    EXPECT_EQ(roundTrip(wide, TypeID::INT64), 0.0); // not worth it
    std::vector<Value> extremes;
    for (int i = 0; i < 3000; i++) {
        extremes.push_back(Value::fixed(LogicalType(TypeID::UINT64),
            i % 2 ? UINT64_MAX - static_cast<uint64_t>(i) : UINT64_MAX - 5000));
    }
    EXPECT_GT(roundTrip(extremes, TypeID::UINT64), 4.0);
    std::vector<Value> small;
    for (int i = 0; i < 3000; i++) {
        small.push_back(Value::fixed(LogicalType(TypeID::INT8), static_cast<int8_t>(i % 3 - 1)));
    }
    EXPECT_GT(roundTrip(small, TypeID::INT8), 3.0);
}

// Row counts around the word and block sizes of the codecs, empty and all-NULL columns, also sliced:
// the kernels' edges, meant to run under compute-sanitizer.
TEST(CompressionTest, EdgeSizesAndNulls) {
    const int sizes[] = {1, 2, 3, 7, 8, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4095, 4096, 4097};
    enum Nulls { NONE, SOME, ALL };
    for (const int n : sizes) {
        for (const Nulls nulls : {NONE, SOME, ALL}) {
            const auto isNull = [&](int i) { return nulls == ALL || (nulls == SOME && i % 3 == 0); };
            std::vector<Value> ints, wide, small, doubles, strings, bools;
            for (int i = 0; i < n; i++) {
                ints.push_back(isNull(i) ? Value::null(TypeID::INT64) : i64(1000000 + i % 1000));
                wide.push_back(isNull(i) ? Value::null(TypeID::INT64) : i64(int64_t{1} << 62 | (i % 7)));
                small.push_back(isNull(i) ? Value::null(TypeID::INT8) : Value::fixed(LogicalType(TypeID::INT8), static_cast<int8_t>(i % 3 - 1)));
                doubles.push_back(isNull(i) ? Value::null(TypeID::DOUBLE) : Value(static_cast<double>(i % 100) * 0.25));
                strings.push_back(isNull(i) ? Value::null(TypeID::STRING) : Value("s" + std::to_string(i % 5)));
                bools.push_back(isNull(i) ? Value::null(TypeID::BOOL) : Value(i % 2 == 0));
            }
            SCOPED_TRACE(std::to_string(n) + " rows, nulls " + std::to_string(static_cast<int>(nulls)));
            for (const bool slice : {false, true}) {
                if (slice && n <= 10) {
                    continue;
                }
                roundTrip(ints, TypeID::INT64, slice);
                roundTrip(wide, TypeID::INT64, slice);
                roundTrip(small, TypeID::INT8, slice);
                roundTrip(doubles, TypeID::DOUBLE, slice);
                roundTrip(strings, TypeID::STRING, slice);
                roundTrip(bools, TypeID::BOOL, slice);
            }
        }
    }
}

TEST(CompressionTest, DatesTimestampsBools) {
    std::vector<Value> d, t, b;
    for (int i = 0; i < 4096; i++) {
        d.push_back(Value::fixed(LogicalType(TypeID::DATE), static_cast<int32_t>(19000 + i % 365)));
        t.push_back(Value::fixed(LogicalType(TypeID::TIMESTAMP), int64_t{1700000000000000} + i * 1000));
        b.push_back(i % 5 == 0 ? Value::null(TypeID::BOOL) : Value(i % 3 == 0));
    }
    EXPECT_GT(roundTrip(d, TypeID::DATE), 2.0);
    EXPECT_GT(roundTrip(t, TypeID::TIMESTAMP), 2.0);
    EXPECT_GT(roundTrip(b, TypeID::BOOL), 4.0);
}

TEST(CompressionTest, StringsDictionary) {
    std::vector<Value> v;
    const char* words[] = {"Chrome", "Firefox", "Internet Explorer", "Safari", "Opera"};
    for (int i = 0; i < 6000; i++) {
        v.push_back(i % 11 == 0 ? Value::null(TypeID::STRING) : Value(words[i % 5]));
    }
    EXPECT_GT(roundTrip(v, TypeID::STRING), 4.0);
    EXPECT_GT(roundTrip(v, TypeID::STRING, true), 4.0);
}

// The compressed bits decoded on the host, the reference for the GPU decoder (GM-03).
namespace {

template<typename T>
std::vector<T> toHostVector(const void* device, size_t n) {
    std::vector<T> out(n);
    GG_CUDA_CHECK(cudaMemcpy(out.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

unsigned __int128 hostUnpack(const std::vector<uint64_t>& words, size_t i, int width) {
    if (width == 0) {
        return 0;
    }
    auto bit = i * width;
    auto word = bit / 64;
    auto shift = bit % 64;
    unsigned __int128 v = static_cast<unsigned __int128>(words[word]) >> shift;
    if (shift + width > 64) {
        v |= static_cast<unsigned __int128>(words[word + 1]) << (64 - shift);
    }
    if (shift + width > 128) {
        v |= static_cast<unsigned __int128>(words[word + 2]) << (128 - shift);
    }
    if (width < 128) {
        v &= (static_cast<unsigned __int128>(1) << width) - 1;
    }
    return v;
}

template<typename T>
T pow10f(int i, bool negative) {
    static const double pos[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12,
        1e13, 1e14, 1e15, 1e16, 1e17, 1e18};
    static const double neg[] = {1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
        1e-11, 1e-12, 1e-13, 1e-14, 1e-15, 1e-16, 1e-17, 1e-18};
    return static_cast<T>(negative ? neg[i] : pos[i]);
}

// Valid rows of a fixed-width column as raw bytes, decoded from `c` on the host.
template<typename T>
std::vector<T> hostDecode(const CompressedColumn& c) {
    std::vector<T> out(c.size);
    using K = CompressedColumn::Kind;
    if (c.kind == K::CONSTANT) {
        for (auto& x : out) {
            std::memcpy(&x, &c.base, sizeof(T));
        }
        return out;
    }
    auto words = toHostVector<uint64_t>(c.packed.data(), c.packed.size() / 8);
    if (c.kind == K::BITPACK) {
        for (size_t i = 0; i < out.size(); i++) {
            auto v = hostUnpack(words, i, c.width) + c.base;
            std::memcpy(&out[i], &v, sizeof(T));
        }
        return out;
    }
    EXPECT_EQ(c.kind, K::ALP);
    if constexpr (std::is_floating_point_v<T>) {
        for (size_t i = 0; i < out.size(); i++) {
            auto n = static_cast<int64_t>(static_cast<uint64_t>(hostUnpack(words, i, c.width)) +
                                          static_cast<uint64_t>(c.base));
            out[i] = static_cast<T>(n) * pow10f<T>(c.alpF, false) * pow10f<T>(c.alpE, true);
        }
        auto positions = toHostVector<int32_t>(c.exceptionPositions->view().head(),
            c.exceptionPositions->size());
        auto values = toHostVector<T>(c.exceptionValues->view().head(), c.exceptionValues->size());
        for (size_t j = 0; j < positions.size(); j++) {
            out[positions[j]] = values[j];
        }
    }
    return out;
}

// GPU decode == host decode == the original, bit by bit on the valid rows.
template<typename T>
void checkBits(const cudf::column_view& original, const CompressedColumn& c) {
    auto back = decompressColumn(c);
    gpu::stream().sync();
    auto n = static_cast<size_t>(original.size());
    auto a = toHostVector<T>(original.head<T>() + original.offset(), n);
    auto b = toHostVector<T>(back->view().template head<T>(), n);
    auto h = hostDecode<T>(c);
    std::vector<cudf::bitmask_type> mask;
    if (original.null_count() > 0) {
        mask = toHostVector<cudf::bitmask_type>(c.nullMask.data(),
            c.nullMask.size() / sizeof(cudf::bitmask_type));
    }
    for (size_t i = 0; i < n; i++) {
        if (!mask.empty() && !((mask[i / 32] >> (i % 32)) & 1)) {
            continue;
        }
        ASSERT_EQ(std::memcmp(&a[i], &b[i], sizeof(T)), 0) << "GPU decode differs at row " << i;
        ASSERT_EQ(std::memcmp(&a[i], &h[i], sizeof(T)), 0) << "host decode differs at row " << i;
    }
}

template<typename T>
const CompressedColumn* expectEncoding(const std::unique_ptr<CompressedColumn>& c,
    CompressedColumn::Kind kind) {
    EXPECT_TRUE(c != nullptr);
    if (c) {
        EXPECT_EQ(c->kind, kind) << c->name();
    }
    return c.get();
}

} // namespace

TEST(CompressionTest, AlpDoublesBitExact) {
    initGpu();
    std::mt19937 rng(5);
    std::vector<Value> prices;
    for (int i = 0; i < 20000; i++) {
        prices.push_back(i % 97 == 0 ? Value::null(TypeID::DOUBLE)
                                     : Value(static_cast<double>(rng() % 100000) / 100.0));
    }
    auto col = valuesToColumn(prices, TypeID::DOUBLE);
    auto c = compressColumn(col->view());
    expectEncoding<double>(c, CompressedColumn::Kind::ALP);
    checkBits<double>(col->view(), *c);
    EXPECT_GT(col->alloc_size(), c->bytes() * 2);
    // Exceptions: values no (e, f) brings back, and -0.0, NaN, infinities.
    std::vector<Value> mixed;
    for (int i = 0; i < 20000; i++) {
        switch (i % 1000) {
        case 1: mixed.push_back(Value(-0.0)); break;
        case 2: mixed.push_back(Value(std::numeric_limits<double>::quiet_NaN())); break;
        case 3: mixed.push_back(Value(std::numeric_limits<double>::infinity())); break;
        case 4: mixed.push_back(Value(3.141592653589793)); break;
        case 5: mixed.push_back(Value(1e300)); break;
        default: mixed.push_back(Value(static_cast<double>(i % 500) * 0.25));
        }
    }
    col = valuesToColumn(mixed, TypeID::DOUBLE);
    c = compressColumn(col->view());
    expectEncoding<double>(c, CompressedColumn::Kind::ALP);
    ASSERT_TRUE(c != nullptr);
    EXPECT_GE(c->exceptionPositions->size(), 100);
    checkBits<double>(col->view(), *c);
    // FLOAT.
    std::vector<Value> floats;
    for (int i = 0; i < 10000; i++) {
        floats.push_back(Value(i % 100 == 7 ? 0.1f : static_cast<float>(i % 3000)));
    }
    col = valuesToColumn(floats, TypeID::FLOAT);
    c = compressColumn(col->view());
    expectEncoding<float>(c, CompressedColumn::Kind::ALP);
    checkBits<float>(col->view(), *c);
    // Random bits do not compress.
    std::vector<Value> random;
    for (int i = 0; i < 5000; i++) {
        uint64_t bits = (static_cast<uint64_t>(rng()) << 32) | rng();
        double d;
        std::memcpy(&d, &bits, 8);
        random.push_back(Value(d));
    }
    col = valuesToColumn(random, TypeID::DOUBLE);
    EXPECT_EQ(compressColumn(col->view()), nullptr);
}

TEST(CompressionTest, ConstantsBitExact) {
    initGpu();
    std::vector<Value> ints(4096, i64(-7));
    auto col = valuesToColumn(ints, TypeID::INT64);
    auto c = compressColumn(col->view());
    expectEncoding<int64_t>(c, CompressedColumn::Kind::CONSTANT);
    checkBits<int64_t>(col->view(), *c);
    std::vector<Value> doubles(3000, Value(1.5));
    doubles[10] = Value::null(TypeID::DOUBLE);
    col = valuesToColumn(doubles, TypeID::DOUBLE);
    c = compressColumn(col->view());
    expectEncoding<double>(c, CompressedColumn::Kind::CONSTANT);
    checkBits<double>(col->view(), *c);
    std::vector<Value> nulls(3000, Value::null(TypeID::STRING));
    col = valuesToColumn(nulls, TypeID::STRING);
    c = compressColumn(col->view());
    expectEncoding<int>(c, CompressedColumn::Kind::CONSTANT);
    EXPECT_EQ(columnToValues(decompressColumn(*c)->view(), TypeID::STRING), nulls);
    std::vector<Value> one(3000, Value("same"));
    EXPECT_GT(roundTrip(one, TypeID::STRING), 100.0);
}

TEST(CompressionTest, Int128BitPackedBitExact) {
    initGpu();
    // INT128 values whose range needs more than 64 bits, and one that needs few.
    auto make = [&](__int128 base, __int128 step) {
        rmm::device_buffer data(4096 * sizeof(__int128), gpu::stream(), gpu::memoryResource());
        std::vector<__int128> host(4096);
        for (int i = 0; i < 4096; i++) {
            host[i] = base + step * (i % 251);
        }
        GG_CUDA_CHECK(cudaMemcpy(data.data(), host.data(), data.size(), cudaMemcpyHostToDevice));
        return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::DECIMAL128, 0}, 4096,
            std::move(data), rmm::device_buffer{}, 0);
    };
    __int128 huge = static_cast<__int128>(1) << 100;
    for (auto [base, step] : {std::pair<__int128, __int128>{-huge, huge / 200},
             std::pair<__int128, __int128>{huge, 3}}) {
        auto col = make(base, step);
        auto c = compressColumn(col->view());
        expectEncoding<__int128>(c, CompressedColumn::Kind::BITPACK);
        checkBits<__int128>(col->view(), *c);
        EXPECT_GT(col->alloc_size(), c->bytes());
    }
    auto constant = make(huge, 0);
    auto c = compressColumn(constant->view());
    expectEncoding<__int128>(c, CompressedColumn::Kind::CONSTANT);
    checkBits<__int128>(constant->view(), *c);
}

TEST(CompressionTest, StringOffsetsRebuilt) {
    initGpu();
    std::vector<Value> unique;
    for (int i = 0; i < 20000; i++) {
        unique.push_back(i % 19 == 0 ? Value::null(TypeID::STRING) : Value("r" + std::to_string(i)));
    }
    auto col = valuesToColumn(unique, TypeID::STRING);
    auto c = compressColumn(col->view());
    expectEncoding<int>(c, CompressedColumn::Kind::STRING_LENGTHS);
    EXPECT_EQ(columnToValues(decompressColumn(*c)->view(), TypeID::STRING), unique);
}

TEST(CompressionTest, NestedChildrenCompressed) {
    initGpu();
    auto listType = LogicalType::list(TypeID::INT64);
    std::vector<Value> lists;
    for (int i = 0; i < 5000; i++) {
        if (i % 13 == 0) {
            lists.push_back(Value::null(listType));
            continue;
        }
        std::vector<Value> items;
        for (int j = 0; j < i % 4; j++) {
            items.push_back(i64(1000 + j));
        }
        lists.push_back(Value::nested(listType, std::move(items)));
    }
    auto col = valuesToColumn(lists, listType);
    auto c = compressColumn(col->view());
    expectEncoding<int>(c, CompressedColumn::Kind::LIST);
    EXPECT_EQ(columnToValues(decompressColumn(*c)->view(), listType), lists);
    // A sliced list keeps the elements before its first row.
    auto copied = std::make_unique<cudf::column>(cudf::slice(col->view(), {100, 4000})[0]);
    auto c2 = compressColumn(copied->view());
    ASSERT_TRUE(c2 != nullptr);
    EXPECT_EQ(columnToValues(decompressColumn(*c2)->view(), listType),
        columnToValues(copied->view(), listType));
    auto structType = LogicalType::structOf({{"a", TypeID::INT32}, {"b", TypeID::STRING}});
    std::vector<Value> structs;
    for (int i = 0; i < 5000; i++) {
        if (i % 17 == 0) {
            structs.push_back(Value::null(structType));
            continue;
        }
        structs.push_back(Value::nested(structType,
            {Value::fixed(LogicalType(TypeID::INT32), i % 5), Value(i % 2 ? "x" : "yy")}));
    }
    col = valuesToColumn(structs, structType);
    c = compressColumn(col->view());
    expectEncoding<int>(c, CompressedColumn::Kind::STRUCT);
    EXPECT_EQ(columnToValues(decompressColumn(*c)->view(), structType), structs);
}
