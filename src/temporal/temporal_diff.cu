#include "temporal/temporal_diff.h"

#include <thrust/binary_search.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/join.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>

#include "expression/cast.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "temporal/detail/device.cuh"
#include "temporal/projection.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;

namespace {

using catalog::property_id_t;
using catalog::table_id_t;

auto counting() {
    return thrust::make_counting_iterator<int64_t>(0);
}

// Rows of a table with all columns, one table.
std::unique_ptr<cudf::table> readAll(const processor::GraphReader& reader, table_id_t table,
    const std::vector<property_id_t>& cols) {
    std::vector<std::unique_ptr<cudf::table>> parts;
    std::vector<cudf::table_view> views;
    for (uint32_t s = 0; s < reader.numSegments(table); ++s) {
        auto c = reader.readSegment(table, s, cols);
        if (c.numRows() > 0) {
            parts.push_back(std::move(c.table));
            views.push_back(parts.back()->view());
        }
    }
    if (views.empty()) {
        return nullptr;
    }
    return views.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream());
}

// The rows of [from, to) (to NULL = +infinity) that contain t, as BOOL8.
std::unique_ptr<cudf::column> visibleAt(cudf::column_view from, std::optional<cudf::column_view> to, const LogicalType& type, int64_t t) {
    const auto n = from.size();
    auto f = timeUnits(from, type, INT64_MAX);
    auto e = to ? timeUnits(*to, type, INT64_MAX) : deviceVector<int64_t>(0);
    auto out = deviceVector<bool>(n);
    const int64_t* fp = f.data();
    const int64_t* ep = to ? e.data() : nullptr;
    bool* o = out.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) { o[i] = fp[i] <= t && (!ep || t < ep[i]); });
    gpu::stream().sync();
    return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::BOOL8}, n, out.release(), rmm::device_buffer{}, 0);
}

int64_t timeFor(const Value& v, const LogicalType& type) {
    return timeOf(v, type, "TEMPORAL_DIFF time");
}

std::unique_ptr<cudf::column> andOf(cudf::column_view a, cudf::column_view b) {
    return cudf::binary_operation(a, b, cudf::binary_operator::LOGICAL_AND, cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
}

// Visibility of nodes given by INTERNAL_ID at t (TD-05), per id; ids of one node table.
std::unique_ptr<cudf::column> endVisible(const processor::GraphReader& reader, table_id_t nodeTable, cudf::column_view ids, int64_t t,
    const Value& given) {
    const auto& entry = reader.catalog().getTable(nodeTable);
    const auto& d = entry.temporal;
    if (d.hasValidTime()) {
        auto got = reader.gather(nodeTable, ids, {d.validFrom, d.validTo});
        return visibleAt(got.table->view().column(0), got.table->view().column(1), entry.findProperty(d.validFrom)->type,
            timeFor(given, entry.findProperty(d.validFrom)->type));
    }
    (void)t;
    cudf::numeric_scalar<bool> yes(true, true, gpu::stream());
    return cudf::make_column_from_scalar(yes, ids.size(), gpu::stream());
}

// An ordinal among the rows with equal keys (parallel rels), appended to a key list.
std::unique_ptr<cudf::table> withOrdinal(cudf::table_view rows, const std::vector<cudf::size_type>& keyIdx) {
    auto order = cudf::sorted_order(rows.select(keyIdx), {}, {}, gpu::stream());
    auto sorted = cudf::gather(rows, order->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
    cudf::groupby::groupby gb(sorted->view().select(keyIdx), cudf::null_policy::INCLUDE, cudf::sorted::YES);
    auto groups = gb.get_groups();
    auto offsets = detail::toDevice(groups.offsets.data(), groups.offsets.size());
    const auto n = sorted->num_rows();
    auto position = deviceVector<int32_t>(n);
    const int32_t* op = offsets.data();
    const int64_t numGroups = static_cast<int64_t>(groups.offsets.size()) - 1;
    int32_t* pp = position.data();
    thrust::for_each_n(policy(), counting(), numGroups, [=] __device__(int64_t g) {
        for (int32_t i = op[g]; i < op[g + 1]; ++i) {
            pp[i] = i - op[g];
        }
    });
    gpu::stream().sync();
    auto cols = sorted->release();
    cols.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n, position.release(), rmm::device_buffer{}, 0));
    return std::make_unique<cudf::table>(std::move(cols));
}

struct TablePart {
    std::string kind, label;
    std::unique_ptr<cudf::table> rows; // ID, key, properties
    std::vector<std::string> propertyNames;
    std::vector<LogicalType> propertyTypes;
};

constexpr int PROP_START = 2; // columns: ID, key STRING, then properties

// Result rows of one table.
std::unique_ptr<cudf::table> diffOf(const TablePart& part, cudf::column_view visible1, cudf::column_view visible2) {
    const auto v = part.rows->view();
    auto before = withOrdinal(cudf::apply_boolean_mask(v, visible1, gpu::stream())->view(), {1});
    auto after = withOrdinal(cudf::apply_boolean_mask(v, visible2, gpu::stream())->view(), {1});
    const auto ordinal = v.num_columns();
    auto keysA = before->view().select({1, ordinal});
    auto keysB = after->view().select({1, ordinal});
    auto [li, ri] = cudf::full_join(keysA, keysB, cudf::null_equality::EQUAL, cudf::get_default_stream());
    const auto n = static_cast<cudf::size_type>(li->size());
    cudf::column_view lm(cudf::data_type{cudf::type_id::INT32}, n, li->data(), nullptr, 0);
    cudf::column_view rm(cudf::data_type{cudf::type_id::INT32}, n, ri->data(), nullptr, 0);
    auto left = cudf::gather(before->view(), lm, cudf::out_of_bounds_policy::NULLIFY, gpu::stream());
    auto right = cudf::gather(after->view(), rm, cudf::out_of_bounds_policy::NULLIFY, gpu::stream());
    auto diff = deviceVector<int64_t>(n);
    {
        const int32_t* lp = li->data();
        const int32_t* rp = ri->data();
        const cudf::size_type nl = before->num_rows(), nr = after->num_rows();
        int64_t* d = diff.data();
        thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
            const bool hasL = lp[i] >= 0 && lp[i] < nl;
            const bool hasR = rp[i] >= 0 && rp[i] < nr;
            d[i] = hasL && hasR ? 0 : hasR ? 1 : -1;
        });
    }
    // Changed properties: (row, position, name, old, new) of each property, row-major at the end.
    std::vector<std::unique_ptr<cudf::table>> changes;
    auto rowNumbers = cudf::sequence(n, cudf::numeric_scalar<int32_t>(0, true, gpu::stream()),
        cudf::numeric_scalar<int32_t>(1, true, gpu::stream()), gpu::stream());
    const LogicalType text(TypeID::STRING);
    auto bothPresent = cudf::binary_operation(left->view().column(0), right->view().column(0), cudf::binary_operator::EQUAL,
        cudf::data_type{cudf::type_id::BOOL8}, gpu::stream()); // NULL unless both versions exist
    for (size_t p = 0; p < part.propertyNames.size(); ++p) {
        const auto column = static_cast<cudf::size_type>(PROP_START + p);
        auto oldText = castColumn(left->view().column(column), part.propertyTypes[p], text);
        auto newText = castColumn(right->view().column(column), part.propertyTypes[p], text);
        auto same = cudf::binary_operation(oldText->view(), newText->view(), cudf::binary_operator::NULL_EQUALS,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        auto differ = cudf::unary_operation(same->view(), cudf::unary_operator::NOT, gpu::stream());
        // Both versions exist (their ids are never NULL) and the texts differ.
        auto exists = cudf::is_valid(bothPresent->view(), gpu::stream());
        auto hit = andOf(differ->view(), exists->view());
        cudf::string_scalar nameScalar(part.propertyNames[p], true, gpu::stream());
        auto names = cudf::make_column_from_scalar(nameScalar, n, gpu::stream());
        auto positions = cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(static_cast<int32_t>(p), true, gpu::stream()), n, gpu::stream());
        changes.push_back(cudf::apply_boolean_mask(
            cudf::table_view({rowNumbers->view(), positions->view(), names->view(), oldText->view(), newText->view()}), hit->view(), gpu::stream()));
    }
    std::unique_ptr<cudf::column> changeLists;
    {
        std::vector<cudf::table_view> views;
        for (const auto& c : changes) {
            views.push_back(c->view());
        }
        std::unique_ptr<cudf::table> all;
        if (!views.empty()) {
            all = cudf::concatenate(views, gpu::stream());
        }
        std::unique_ptr<cudf::column> offsets;
        std::vector<std::unique_ptr<cudf::column>> fields;
        cudf::size_type elements = 0;
        if (all && all->num_rows() > 0) {
            all = cudf::sort_by_key(all->view(), all->view().select({0, 1}), {cudf::order::ASCENDING, cudf::order::ASCENDING}, {},
                gpu::stream());
            elements = all->num_rows();
            auto off = deviceVector<int32_t>(n + 1);
            const int32_t* rows = all->view().column(0).data<int32_t>();
            thrust::lower_bound(policy(), rows, rows + elements, thrust::make_counting_iterator<int32_t>(0),
                thrust::make_counting_iterator<int32_t>(n + 1), off.begin());
            gpu::stream().sync();
            offsets = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32}, n + 1, off.release(), rmm::device_buffer{}, 0);
            auto cols = all->release();
            fields.push_back(std::move(cols[2]));
            fields.push_back(std::move(cols[3]));
            fields.push_back(std::move(cols[4]));
        } else {
            offsets = cudf::make_column_from_scalar(cudf::numeric_scalar<int32_t>(0, true, gpu::stream()), n + 1, gpu::stream());
            for (int i = 0; i < 3; ++i) {
                fields.push_back(cudf::make_empty_column(cudf::type_id::STRING));
            }
        }
        auto child = cudf::make_structs_column(elements, std::move(fields), 0, rmm::device_buffer{}, gpu::stream());
        changeLists = cudf::make_lists_column(n, std::move(offsets), std::move(child), 0, rmm::device_buffer{});
    }
    // Output columns.
    std::vector<std::unique_ptr<cudf::column>> out;
    const auto ns = static_cast<cudf::size_type>(diff.size());
    out.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT64}, ns, diff.release(), rmm::device_buffer{}, 0));
    out.push_back(cudf::make_column_from_scalar(cudf::string_scalar(part.kind, true, gpu::stream()), n, gpu::stream()));
    out.push_back(cudf::make_column_from_scalar(cudf::string_scalar(part.label, true, gpu::stream()), n, gpu::stream()));
    // key: from whichever side exists.
    auto key = cudf::replace_nulls(left->view().column(1), right->view().column(1), gpu::stream());
    out.push_back(std::move(key));
    out.push_back(std::make_unique<cudf::column>(left->view().column(0), gpu::stream()));
    out.push_back(std::make_unique<cudf::column>(right->view().column(0), gpu::stream()));
    out.push_back(std::move(changeLists));
    return std::make_unique<cudf::table>(std::move(out));
}

} // namespace

processor::Schema temporalDiffSchema() {
    processor::Schema s;
    s.add("_diff", TypeID::INT64);
    s.add("kind", TypeID::STRING);
    s.add("label", TypeID::STRING);
    s.add("key", TypeID::STRING);
    s.add("before", TypeID::INTERNAL_ID);
    s.add("after", TypeID::INTERNAL_ID);
    s.add("changes", LogicalType::list(LogicalType::structOf({StructField("property", TypeID::STRING),
                         StructField("old", TypeID::STRING), StructField("new", TypeID::STRING)})));
    return s;
}

Chunk temporalDiffTable(const TemporalDiffRequest& request, const processor::GraphReader& reader) {
    const auto& catalog = reader.catalog();
    const LogicalType text(TypeID::STRING);
    std::vector<std::unique_ptr<cudf::table>> results;
    auto properties = [&](const catalog::TableEntry& entry, TablePart& part, std::vector<property_id_t>& cols) {
        const auto& d = entry.temporal;
        for (const auto& p : entry.properties) {
            if (p.id == d.validFrom || p.id == d.validTo || p.id == d.eventTime || p.id == entry.primaryKey) {
                continue;
            }
            part.propertyNames.push_back(p.name);
            part.propertyTypes.push_back(p.type);
            cols.push_back(p.id);
        }
    };
    // [time columns, key column(s)] are read too, past the part's columns.
    auto ownVisible = [&](const catalog::TableEntry& entry, const cudf::table_view& v, int firstTime, const Value& t) {
        const auto& d = entry.temporal;
        if (d.hasValidTime()) {
            const auto& type = entry.findProperty(d.validFrom)->type;
            return visibleAt(v.column(firstTime), v.column(firstTime + 1), type, timeFor(t, type));
        }
        if (d.hasEventTime()) {
            const auto& type = entry.findProperty(d.eventTime)->type;
            return visibleAt(v.column(firstTime), std::nullopt, type, timeFor(t, type));
        }
        cudf::numeric_scalar<bool> yes(true, true, gpu::stream());
        return cudf::make_column_from_scalar(yes, v.num_rows(), gpu::stream());
    };
    auto timeColumns = [](const catalog::TableEntry& entry) {
        std::vector<property_id_t> cols;
        const auto& d = entry.temporal;
        if (d.hasValidTime()) {
            cols = {d.validFrom, d.validTo};
        } else if (d.hasEventTime()) {
            cols = {d.eventTime};
        }
        return cols;
    };
    for (const auto& name : request.nodeTables) {
        const auto* entry = catalog.findTable(name);
        if (!entry || !entry->isNode()) {
            throw BinderException("TEMPORAL_DIFF: " + name + " is not a node table.");
        }
        TablePart part{"NODE", entry->name, nullptr, {}, {}};
        std::vector<property_id_t> cols{processor::ID_COLUMN, entry->primaryKey};
        properties(*entry, part, cols);
        const auto firstTime = static_cast<int>(cols.size());
        for (auto c : timeColumns(*entry)) {
            cols.push_back(c);
        }
        auto all = readAll(reader, entry->id, cols);
        if (!all) {
            continue;
        }
        auto v1 = ownVisible(*entry, all->view(), firstTime, request.t1);
        auto v2 = ownVisible(*entry, all->view(), firstTime, request.t2);
        auto released = all->release();
        released[1] = castColumn(released[1]->view(), entry->primaryKeyProperty().type, text);
        part.rows = std::make_unique<cudf::table>(std::move(released));
        results.push_back(diffOf(part, v1->view(), v2->view()));
    }
    for (const auto& name : request.relTables) {
        const auto* entry = catalog.findTable(name);
        if (!entry || !entry->isRel()) {
            throw BinderException("TEMPORAL_DIFF: " + name + " is not a relationship table.");
        }
        for (const auto& conn : entry->connections) {
            TablePart part{"REL", entry->name, nullptr, {}, {}};
            // ID, key (filled below), properties, times, SRC, DST.
            std::vector<property_id_t> cols{processor::ID_COLUMN, processor::SRC_COLUMN};
            properties(*entry, part, cols);
            const auto firstTime = static_cast<int>(cols.size());
            for (auto c : timeColumns(*entry)) {
                cols.push_back(c);
            }
            const auto dstAt = static_cast<int>(cols.size());
            cols.push_back(processor::DST_COLUMN);
            auto all = readAll(reader, conn.id, cols);
            if (!all) {
                continue;
            }
            const auto view = all->view();
            auto own1 = ownVisible(*entry, view, firstTime, request.t1);
            auto own2 = ownVisible(*entry, view, firstTime, request.t2);
            // TD-05: both end nodes visible.
            auto s1 = endVisible(reader, conn.src, view.column(1), 0, request.t1);
            auto d1 = endVisible(reader, conn.dst, view.column(dstAt), 0, request.t1);
            auto s2 = endVisible(reader, conn.src, view.column(1), 0, request.t2);
            auto d2 = endVisible(reader, conn.dst, view.column(dstAt), 0, request.t2);
            auto v1 = andOf(andOf(own1->view(), s1->view())->view(), d1->view());
            auto v2 = andOf(andOf(own2->view(), s2->view())->view(), d2->view());
            // key: the end nodes' primary keys as text.
            const auto& srcEntry = catalog.getTable(conn.src);
            const auto& dstEntry = catalog.getTable(conn.dst);
            auto srcKey = reader.gather(conn.src, view.column(1), {srcEntry.primaryKey});
            auto dstKey = reader.gather(conn.dst, view.column(dstAt), {dstEntry.primaryKey});
            auto srcText = castColumn(srcKey.table->view().column(0), srcEntry.primaryKeyProperty().type, text);
            auto dstText = castColumn(dstKey.table->view().column(0), dstEntry.primaryKeyProperty().type, text);
            auto key = cudf::strings::concatenate(cudf::table_view({srcText->view(), dstText->view()}),
                cudf::string_scalar("->", true, gpu::stream()), cudf::string_scalar("", false, gpu::stream()),
                cudf::strings::separator_on_nulls::YES, gpu::stream());
            auto released = all->release();
            released[1] = std::move(key);
            part.rows = std::make_unique<cudf::table>(std::move(released));
            results.push_back(diffOf(part, v1->view(), v2->view()));
        }
    }
    const auto schema = temporalDiffSchema();
    if (results.empty()) {
        std::vector<std::unique_ptr<cudf::column>> empty;
        for (const auto& t : schema.types) {
            empty.push_back(processor::makeColumn({}, t));
        }
        return processor::makeChunk(std::make_unique<cudf::table>(std::move(empty)), schema);
    }
    std::vector<cudf::table_view> views;
    for (const auto& r : results) {
        views.push_back(r->view());
    }
    auto all = views.size() == 1 ? std::move(results[0]) : cudf::concatenate(views, gpu::stream());
    gpu::stream().sync();
    return processor::makeChunk(std::move(all), schema);
}

} // namespace creekdb::temporal
