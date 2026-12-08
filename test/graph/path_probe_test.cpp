#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table_view.hpp>

#include "graph/path_probe.h"
#include "graph/recursive.h"
#include "test_util.h"

using namespace creekdb;
using namespace creekdb::graph;
using namespace creekdb::graph::test;

namespace {

std::unique_ptr<cudf::column> strings(const std::vector<std::string>& values) {
    std::string chars;
    std::vector<int32_t> offsets{0};
    for (auto& v : values) {
        chars += v;
        offsets.push_back(int32_t(chars.size()));
    }
    auto c = toDevice(std::vector<char>(chars.begin(), chars.end()));
    auto o = toColumn(offsets);
    return cudf::make_strings_column(int(values.size()), std::move(o), c.release(), 0, {});
}

std::vector<std::string> stringsToHost(cudf::column_view col, std::vector<bool>* valid) {
    cudf::strings_column_view sv(col);
    auto offsets = columnToHost<int32_t>(sv.offsets());
    auto chars = toHost(sv.chars_begin(gpu::stream()), sv.chars_size(gpu::stream()));
    std::vector<uint32_t> mask;
    if (col.nullable()) mask = toHost(col.null_mask(), (col.size() + 31) / 32);
    std::vector<std::string> out;
    for (int i = 0; i < col.size(); i++) {
        out.emplace_back(chars.begin() + offsets[i], chars.begin() + offsets[i + 1]);
        if (valid) valid->push_back(mask.empty() || ((mask[i / 32] >> (i % 32)) & 1));
    }
    return out;
}

} // namespace

class PathProbeTest : public GraphTest {};

TEST_F(PathProbeTest, ListsOfIdsAcrossTables) {
    // Node table 3: names a, b; node table 4: names c, d; table 9 has no name property.
    auto names3 = strings({"a", "b"});
    auto names4 = strings({"c", "d"});
    auto ages3 = toColumn(std::vector<int64_t>{30, 40});
    auto ages4 = toColumn(std::vector<int64_t>{50, 60});
    // Lists: [3:0], [], [4:1, 9:0, 3:1]
    auto offsets = toColumn(std::vector<int32_t>{0, 1, 1, 4});
    auto child = toColumn(std::vector<int64_t>{makeInternalId(3, 0), makeInternalId(4, 1),
        makeInternalId(9, 0), makeInternalId(3, 1)});
    auto lists = cudf::make_lists_column(3, std::move(offsets), std::move(child), 0, {});
    int calls = 0;
    PropertyFetch fetchName = [&](uint32_t table, cudf::column_view rows)
        -> std::unique_ptr<cudf::column> {
        calls++;
        if (table == 9) return nullptr;
        auto& src = table == 3 ? names3 : names4;
        return std::move(cudf::gather(cudf::table_view({src->view()}), rows)->release()[0]);
    };
    auto names = probeListProperty(lists->view(), {3, 4, 9}, fetchName,
        cudf::data_type{cudf::type_id::STRING});
    EXPECT_EQ(calls, 3);
    cudf::lists_column_view lv(names->view());
    EXPECT_EQ(columnToHost<int32_t>(lv.offsets()), (std::vector<int32_t>{0, 1, 1, 4}));
    std::vector<bool> valid;
    auto values = stringsToHost(lv.child(), &valid);
    EXPECT_EQ(values[0], "a");
    EXPECT_EQ(values[1], "d");
    EXPECT_EQ(values[3], "b");
    EXPECT_EQ(valid, (std::vector<bool>{true, true, false, true}));

    PropertyFetch fetchAge = [&](uint32_t table, cudf::column_view rows)
        -> std::unique_ptr<cudf::column> {
        auto& src = table == 3 ? ages3 : ages4;
        return std::move(cudf::gather(cudf::table_view({src->view()}), rows)->release()[0]);
    };
    // Flat column, only table 4 listed: others are null.
    auto ids = toColumn(std::vector<int64_t>{makeInternalId(4, 0), makeInternalId(3, 1)});
    auto ages = probeProperty(ids->view(), {4}, fetchAge, cudf::data_type{cudf::type_id::INT64});
    EXPECT_EQ(columnToHost<int64_t>(ages->view())[0], 50);
    EXPECT_EQ(ages->null_count(), 1);
    // A sliced list column (rows 1..2).
    auto sliced = cudf::slice(lists->view(), {1, 3})[0];
    auto slicedAges = probeListProperty(sliced, {3, 4}, fetchAge,
        cudf::data_type{cudf::type_id::INT64});
    cudf::lists_column_view sl(slicedAges->view());
    EXPECT_EQ(columnToHost<int32_t>(sl.offsets()), (std::vector<int32_t>{0, 0, 3}));
    auto sv = columnToHost<int64_t>(sl.child());
    EXPECT_EQ(sv[0], 60);
    EXPECT_EQ(sv[2], 40);
    EXPECT_EQ(sl.child().null_count(), 1);
}
