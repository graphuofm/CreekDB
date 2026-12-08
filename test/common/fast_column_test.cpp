#include <gtest/gtest.h>

#include <string>
#include <vector>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include "common/fast_column.h"
#include "common/gpu.h"

using namespace creekdb;

namespace {

template<typename T>
std::vector<T> toHost(const cudf::column_view& c) {
    std::vector<T> out(static_cast<size_t>(c.size()));
    if (!out.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(out.data(), c.data<T>(), out.size() * sizeof(T), cudaMemcpyDeviceToHost,
            gpu::stream().get()));
        gpu::stream().sync();
    }
    return out;
}

template<typename T>
std::unique_ptr<cudf::column> fromHost(const std::vector<T>& v, cudf::type_id type) {
    rmm::device_buffer data(v.data(), v.size() * sizeof(T), gpu::stream(), gpu::memoryResource());
    return std::make_unique<cudf::column>(cudf::data_type{type}, static_cast<cudf::size_type>(v.size()),
        std::move(data), rmm::device_buffer{}, 0);
}

std::vector<bool> validity(const cudf::column_view& c) {
    std::vector<bool> out;
    if (!c.nullable()) {
        return std::vector<bool>(static_cast<size_t>(c.size()), true);
    }
    const auto words = cudf::num_bitmask_words(c.size() + c.offset());
    std::vector<cudf::bitmask_type> mask(words);
    GG_CUDA_CHECK(cudaMemcpyAsync(mask.data(), c.null_mask(), words * sizeof(cudf::bitmask_type),
        cudaMemcpyDeviceToHost, gpu::stream().get()));
    gpu::stream().sync();
    for (cudf::size_type i = 0; i < c.size(); i++) {
        out.push_back(cudf::bit_is_set(mask.data(), i + c.offset()));
    }
    return out;
}

} // namespace

TEST(FastColumnTest, Int64WithConstant) {
    gpu::initialize(0, uint64_t{1} << 30);
    auto in = fromHost<int64_t>({1, -2, 3, INT64_MAX}, cudf::type_id::INT64);
    EXPECT_EQ(toHost<int64_t>(gpu::int64WithConstant(in->view(), 5, cudf::binary_operator::ADD)->view()),
        (std::vector<int64_t>{6, 3, 8, INT64_MIN + 4}));
    EXPECT_EQ(toHost<int64_t>(gpu::int64WithConstant(in->view(), 1, cudf::binary_operator::SUB)->view()),
        (std::vector<int64_t>{0, -3, 2, INT64_MAX - 1}));
    EXPECT_EQ(toHost<int64_t>(gpu::int64WithConstant(in->view(), 6, cudf::binary_operator::BITWISE_AND)->view()),
        (std::vector<int64_t>{0, 6, 2, 6}));
    EXPECT_EQ(toHost<int64_t>(gpu::int64WithConstant(in->view(), 8, cudf::binary_operator::BITWISE_OR)->view()),
        (std::vector<int64_t>{9, -2, 11, INT64_MAX}));
    EXPECT_EQ(gpu::int64WithConstant(in->view(), 1, cudf::binary_operator::ADD)->type().id(), cudf::type_id::INT64);
    auto none = fromHost<int64_t>({}, cudf::type_id::INT64);
    EXPECT_EQ(gpu::int64WithConstant(none->view(), 1, cudf::binary_operator::ADD)->size(), 0);
}

TEST(FastColumnTest, Int64WithConstantKeepsNullsOfSlices) {
    gpu::initialize(0, uint64_t{1} << 30);
    auto in = fromHost<int64_t>({10, 20, 30, 40, 50, 60}, cudf::type_id::INT64);
    // Rows 1 and 4 are NULL.
    std::vector<cudf::bitmask_type> mask(cudf::bitmask_allocation_size_bytes(6) / sizeof(cudf::bitmask_type), 0);
    mask[0] = 0b101101;
    in->set_null_mask(rmm::device_buffer(mask.data(), mask.size() * sizeof(cudf::bitmask_type), gpu::stream(),
                          gpu::memoryResource()),
        2);
    auto slice = cudf::slice(in->view(), {1, 5}, gpu::stream())[0];
    auto out = gpu::int64WithConstant(slice, 1, cudf::binary_operator::ADD);
    EXPECT_EQ(out->size(), 4);
    EXPECT_EQ(out->null_count(), 2);
    EXPECT_EQ(validity(out->view()), (std::vector<bool>{false, true, true, false}));
    auto values = toHost<int64_t>(out->view());
    EXPECT_EQ(values[1], 31);
    EXPECT_EQ(values[2], 41);
}

TEST(FastColumnTest, Sequences) {
    gpu::initialize(0, uint64_t{1} << 30);
    EXPECT_EQ(toHost<int64_t>(gpu::int64Sequence(5, 4)->view()), (std::vector<int64_t>{5, 6, 7, 8}));
    EXPECT_EQ(toHost<int64_t>(gpu::int64Sequence(10, 3, -4)->view()), (std::vector<int64_t>{10, 6, 2}));
    EXPECT_EQ(gpu::int64Sequence(0, 0)->size(), 0);
    // More rows than one block of threads: every block fills its own rows.
    auto many = toHost<int64_t>(gpu::int64Sequence(0, 100000)->view());
    for (size_t i = 0; i < many.size(); i++) {
        ASSERT_EQ(many[i], static_cast<int64_t>(i));
    }
}

TEST(FastColumnTest, Constants) {
    gpu::initialize(0, uint64_t{1} << 30);
    auto yes = gpu::boolConstant(true, 3);
    EXPECT_EQ(yes->type().id(), cudf::type_id::BOOL8);
    EXPECT_EQ(toHost<uint8_t>(yes->view()), (std::vector<uint8_t>{1, 1, 1}));
    EXPECT_EQ(toHost<uint8_t>(gpu::boolConstant(false, 2)->view()), (std::vector<uint8_t>{0, 0}));
    EXPECT_EQ(toHost<int32_t>(gpu::zeroColumn(cudf::data_type{cudf::type_id::INT32}, 2)->view()),
        (std::vector<int32_t>{0, 0}));
    EXPECT_EQ(gpu::zeroColumn(cudf::data_type{cudf::type_id::INT8}, 0)->size(), 0);
}

TEST(FastColumnTest, RepeatFirstRowEveryWidth) {
    gpu::initialize(0, uint64_t{1} << 30);
    auto check = [](auto value, cudf::type_id type) {
        using T = decltype(value);
        auto one = fromHost<T>({value}, type);
        auto out = gpu::repeatFirstRow(one->view(), 1000);
        EXPECT_EQ(out->type().id(), type);
        EXPECT_EQ(out->null_count(), 0);
        auto host = toHost<T>(out->view());
        for (const auto& v : host) {
            ASSERT_EQ(v, value);
        }
        EXPECT_EQ(gpu::repeatFirstRow(one->view(), 0)->size(), 0);
    };
    check(static_cast<int8_t>(-3), cudf::type_id::INT8);
    check(static_cast<int16_t>(-300), cudf::type_id::INT16);
    check(static_cast<int32_t>(-70000), cudf::type_id::INT32);
    check(static_cast<int64_t>(-5000000000), cudf::type_id::INT64);
    check(2.5, cudf::type_id::FLOAT64);
    // Decimal columns keep their scale.
    __int128 wide = (static_cast<__int128>(1) << 100) + 7;
    rmm::device_buffer data(&wide, sizeof(wide), gpu::stream(), gpu::memoryResource());
    const cudf::data_type decimal{cudf::type_id::DECIMAL128, -2};
    cudf::column one(decimal, 1, std::move(data), rmm::device_buffer{}, 0);
    auto out = gpu::repeatFirstRow(one.view(), 300);
    EXPECT_EQ(out->type(), decimal);
    for (const auto& v : toHost<__int128>(out->view())) {
        ASSERT_TRUE(v == wide);
    }
    EXPECT_FALSE(gpu::canRepeatFirstRow(cudf::data_type{cudf::type_id::STRING}));
    EXPECT_FALSE(gpu::canRepeatFirstRow(cudf::data_type{cudf::type_id::LIST}));
}

namespace {

std::unique_ptr<cudf::column> stringsColumn(const std::vector<const char*>& values) {
    std::vector<int32_t> offsets{0};
    std::string chars;
    std::vector<cudf::bitmask_type> mask(cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(values.size())) / sizeof(cudf::bitmask_type), 0);
    cudf::size_type nulls = 0;
    for (size_t i = 0; i < values.size(); i++) {
        if (values[i]) {
            chars += values[i];
            mask[i / 32] |= cudf::bitmask_type{1} << (i % 32);
        } else {
            nulls++;
        }
        offsets.push_back(static_cast<int32_t>(chars.size()));
    }
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(fromHost<int32_t>(offsets, cudf::type_id::INT32));
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::STRING}, static_cast<cudf::size_type>(values.size()),
        rmm::device_buffer(chars.data(), chars.size(), gpu::stream(), gpu::memoryResource()),
        nulls ? rmm::device_buffer(mask.data(), mask.size() * sizeof(cudf::bitmask_type), gpu::stream(), gpu::memoryResource())
              : rmm::device_buffer{},
        nulls, std::move(children));
}

// The strings of a column as written by cuDF's own gather, as a check of the layout too.
std::vector<std::string> stringsOf(const cudf::column_view& c) {
    auto valid = validity(c);
    auto offsets = toHost<int32_t>(c.child(0));
    std::string chars(static_cast<size_t>(cudf::strings_column_view(c).chars_size(gpu::stream())), '\0');
    if (!chars.empty()) {
        GG_CUDA_CHECK(cudaMemcpyAsync(chars.data(), c.head<char>(), chars.size(), cudaMemcpyDeviceToHost, gpu::stream().get()));
        gpu::stream().sync();
    }
    std::vector<std::string> out;
    for (cudf::size_type i = 0; i < c.size(); i++) {
        const auto at = static_cast<size_t>(i + c.offset());
        out.push_back(valid[static_cast<size_t>(i)] ? chars.substr(static_cast<size_t>(offsets[at]), static_cast<size_t>(offsets[at + 1] - offsets[at])) : "<null>");
    }
    return out;
}

} // namespace

TEST(FastColumnTest, GatherFastEqualsCudf) {
    gpu::initialize(0, uint64_t{1} << 30);
    auto ints = fromHost<int64_t>({10, 20, 30, 40, 50, 60}, cudf::type_id::INT64);
    std::vector<cudf::bitmask_type> mask(cudf::bitmask_allocation_size_bytes(6) / sizeof(cudf::bitmask_type), 0);
    mask[0] = 0b101101; // rows 1 and 4 are NULL
    auto nullable = fromHost<int32_t>({1, 2, 3, 4, 5, 6}, cudf::type_id::INT32);
    nullable->set_null_mask(rmm::device_buffer(mask.data(), mask.size() * sizeof(cudf::bitmask_type), gpu::stream(), gpu::memoryResource()), 2);
    auto bytes = fromHost<uint8_t>({1, 0, 1, 0, 1, 0}, cudf::type_id::BOOL8);
    auto text = stringsColumn({"a", nullptr, "", "dddd", "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee", "f"});
    auto plainText = stringsColumn({"x", "yy", "zzz", "", "v", "w"});
    cudf::table_view source({ints->view(), nullable->view(), bytes->view(), text->view(), plainText->view()});
    for (auto map : {std::vector<int32_t>{5, 0, 3, 3, 1, 4, 2}, std::vector<int32_t>{1}, std::vector<int32_t>{2}, std::vector<int32_t>{0, 3}}) {
        auto map32 = fromHost<int32_t>(map, cudf::type_id::INT32);
        std::vector<int64_t> wide(map.begin(), map.end());
        auto map64 = fromHost<int64_t>(wide, cudf::type_id::INT64);
        ASSERT_TRUE(gpu::canGatherFast(source, map32->view()));
        auto expected = cudf::gather(source, map32->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
        for (const auto* m : {map32.get(), map64.get()}) {
            auto got = gpu::gatherFast(source, m->view());
            ASSERT_EQ(got->num_columns(), source.num_columns());
            EXPECT_EQ(toHost<int64_t>(got->view().column(0)), toHost<int64_t>(expected->view().column(0)));
            EXPECT_EQ(validity(got->view().column(1)), validity(expected->view().column(1)));
            EXPECT_EQ(got->view().column(1).null_count(), expected->view().column(1).null_count());
            EXPECT_EQ(got->view().column(0).type(), expected->view().column(0).type());
            EXPECT_EQ(got->view().column(2).type(), expected->view().column(2).type());
            EXPECT_EQ(toHost<uint8_t>(got->view().column(2)), toHost<uint8_t>(expected->view().column(2)));
            auto gotValid = validity(got->view().column(1));
            auto wantValues = toHost<int32_t>(expected->view().column(1));
            auto gotValues = toHost<int32_t>(got->view().column(1));
            for (size_t i = 0; i < gotValid.size(); i++) {
                if (gotValid[i]) {
                    EXPECT_EQ(gotValues[i], wantValues[i]);
                }
            }
            EXPECT_EQ(stringsOf(got->view().column(3)), stringsOf(expected->view().column(3)));
            EXPECT_EQ(got->view().column(3).null_count(), expected->view().column(3).null_count());
            EXPECT_EQ(stringsOf(got->view().column(4)), stringsOf(expected->view().column(4)));
            // Offsets are INT32, as cuDF's strings column needs below 2 GiB.
            EXPECT_EQ(got->view().column(3).child(0).type().id(), cudf::type_id::INT32);
            EXPECT_EQ(got->view().column(3).child(0).size(), static_cast<cudf::size_type>(map.size()) + 1);
        }
    }
    // Slices of the source.
    auto parts = cudf::slice(source, {2, 6}, gpu::stream())[0];
    auto map = fromHost<int32_t>({3, 0, 2}, cudf::type_id::INT32);
    auto got = gpu::gatherFast(parts, map->view());
    auto expected = cudf::gather(parts, map->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
    EXPECT_EQ(toHost<int64_t>(got->view().column(0)), toHost<int64_t>(expected->view().column(0)));
    EXPECT_EQ(validity(got->view().column(1)), validity(expected->view().column(1)));
    EXPECT_EQ(stringsOf(got->view().column(3)), stringsOf(expected->view().column(3)));
    // A bound clamps positions instead of reading outside the column.
    auto wild = fromHost<int64_t>({1, 100000000, -5}, cudf::type_id::INT64);
    auto clamped = gpu::gatherFast(source, wild->view(), 6);
    EXPECT_EQ(toHost<int64_t>(clamped->view().column(0)), (std::vector<int64_t>{20, 60, 10}));
    EXPECT_EQ(stringsOf(clamped->view().column(3))[1], "f");
    // What it does not do.
    auto many = gpu::int64Sequence(0, 5000);
    EXPECT_FALSE(gpu::canGatherFast(cudf::table_view({many->view()}), many->view()));
    auto none = fromHost<int32_t>({}, cudf::type_id::INT32);
    EXPECT_FALSE(gpu::canGatherFast(source, none->view()));
}

TEST(FastColumnTest, PositiveRows) {
    gpu::initialize(0, uint64_t{1} << 30);
    auto in = fromHost<int64_t>({0, 3, 0, 0, 1, -2}, cudf::type_id::INT64);
    EXPECT_EQ(toHost<int32_t>(gpu::positiveRows(in->view())->view()), (std::vector<int32_t>{1, 4}));
    auto none = fromHost<int64_t>({}, cudf::type_id::INT64);
    EXPECT_EQ(gpu::positiveRows(none->view())->size(), 0);
}

TEST(FastColumnTest, Int64Stats) {
    gpu::initialize(0, uint64_t{1} << 30);
    auto in = fromHost<int64_t>({1, 5, 2}, cudf::type_id::INT64);
    auto stats = gpu::int64Stats(in->view());
    EXPECT_EQ(stats.sum, 8);
    EXPECT_EQ(stats.max, 5);
    auto slice = cudf::slice(in->view(), {0, 1}, gpu::stream())[0];
    EXPECT_EQ(gpu::int64Stats(slice).sum, 1);
    auto none = fromHost<int64_t>({}, cudf::type_id::INT64);
    EXPECT_EQ(gpu::int64Stats(none->view()).sum, 0);
    auto negative = fromHost<int64_t>({-4, -9}, cudf::type_id::INT64);
    EXPECT_EQ(gpu::int64Stats(negative->view()).max, -4);
    auto many = gpu::int64Sequence(1, 100000);
    EXPECT_EQ(gpu::int64Stats(many->view()).sum, int64_t{100000} * 100001 / 2);
}
