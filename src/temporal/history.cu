// Version history of entities (guide/10 TQ-09, TA-07): HISTORY(n), VALUE_AT(n.p, t),
// PROPERTY_HISTORY(n.p), PROPERTY_SERIES(n.p, from, to, step). An entity is a primary key (nodes) or
// a (source, destination) pair (rels); its versions are all rows with that key. The binder
// (binder/temporal_binder.cpp) turns them into the functions registered here, with the variable's
// INTERNAL_ID column and a typed NULL literal that only carries the result type. For a chunk: the
// rows of each table are hash-joined with the table's versions, the pairs sorted by (row, start), so
// a row's versions are one sorted segment; then one kernel per function. All on the GPU.

#include <algorithm>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include <thrust/binary_search.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>

#include <cudf/binaryop.hpp>
#include <cudf/filling.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/valid_if.cuh>
#include <cudf/join/hash_join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>

#include "common/cudf_types.h"
#include "expression/evaluator.h"
#include "expression/function_registry.h"
#include "creekdb/exception.h"
#include "graph/csr.h"
#include "processor/chunk_util.h"
#include "processor/graph_reader.h"
#include "processor/operator/scan.h"
#include "temporal/detail/device.cuh"
#include "temporal/projection.h"

namespace creekdb::temporal {

using detail::deviceVector;
using detail::policy;
using processor::GraphReader;

namespace {

auto counting(int64_t i = 0) {
    return thrust::make_counting_iterator<int64_t>(i);
}

struct IsSet {
    __device__ bool operator()(uint8_t b) const { return b != 0; }
};

std::pair<rmm::device_buffer, cudf::size_type> maskOf(const rmm::device_uvector<uint8_t>& valid) {
    return cudf::detail::valid_if(valid.begin(), valid.end(), IsSet{}, gpu::stream(), gpu::memoryResource());
}

template<typename T>
std::unique_ptr<cudf::column> fixed(cudf::type_id id, rmm::device_uvector<T> v, rmm::device_buffer mask = {},
    cudf::size_type nulls = 0) {
    const auto n = static_cast<cudf::size_type>(v.size());
    return std::make_unique<cudf::column>(cudf::data_type{id}, n, v.release(), std::move(mask), nulls);
}

const GraphReader& readerOf(const ExecContext& c, const char* fn) {
    const auto* reader = static_cast<const GraphReader*>(c.eval.reader);
    if (!reader) {
        throw RuntimeException(std::string(fn) + " needs a transaction.");
    }
    return *reader;
}

// The table ids (node table or rel FROM-TO pair) among the INTERNAL_IDs, on the host.
std::vector<catalog::table_id_t> tablesIn(cudf::column_view ids) {
    auto tables = processor::tableIdsOf(ids);
    auto distinct = cudf::distinct(cudf::table_view({tables->view()}), {0}, cudf::duplicate_keep_option::KEEP_ANY,
        cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL, gpu::stream());
    auto host = processor::copyColumnToHost(distinct->view().column(0), LogicalType(TypeID::INT64));
    std::vector<catalog::table_id_t> out;
    for (const auto& v : host) {
        if (!v.isNull()) {
            out.push_back(static_cast<catalog::table_id_t>(v.get<int64_t>()));
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

// One row per (input row, version of its entity), sorted by (row, start). start / end are in the
// unit of the valid-time type; end INT64_MAX = unbounded.
struct Versions {
    std::unique_ptr<cudf::column> row;   // INT32
    std::unique_ptr<cudf::column> start; // INT64
    std::unique_ptr<cudf::column> end;   // INT64
    std::unique_ptr<cudf::column> id;    // INT64, INTERNAL_ID of the version
    std::unique_ptr<cudf::column> value; // the property; may be null when none was asked for
    LogicalType timeType;
};

// A column in the time unit, end NULL = nullValue.
std::unique_ptr<cudf::column> unitColumn(cudf::column_view c, const LogicalType& type, int64_t nullValue) {
    return fixed(cudf::type_id::INT64, timeUnits(c, type, nullValue));
}

Versions versionsOf(const GraphReader& reader, cudf::column_view ids, const std::string& property, const char* fn) {
    const auto& catalog = reader.catalog();
    std::vector<std::unique_ptr<cudf::table>> parts;
    Versions out;
    bool haveType = false;
    for (auto tableId : tablesIn(ids)) {
        const auto* owner = catalog.findRelTableOfConnection(tableId);
        const bool isNode = !owner;
        if (isNode) {
            owner = &catalog.getTable(tableId);
        }
        if (!owner || !owner->temporal.hasValidTime()) {
            throw BinderException(std::string(fn) + " needs a table with VALID TIME.");
        }
        const auto& vf = *owner->findProperty(owner->temporal.validFrom);
        const auto& vt = *owner->findProperty(owner->temporal.validTo);
        if (haveType && vf.type != out.timeType) {
            throw BinderException(std::string(fn) + ": the tables' valid-time columns differ in type.");
        }
        out.timeType = vf.type;
        haveType = true;
        std::vector<catalog::property_id_t> keyCols;
        if (isNode) {
            keyCols.push_back(owner->primaryKey);
        } else {
            keyCols = {processor::SRC_COLUMN, processor::DST_COLUMN};
        }
        // Input rows of this table and their keys.
        auto tableIds = processor::tableIdsOf(ids);
        cudf::numeric_scalar<int64_t> me(static_cast<int64_t>(tableId), true, gpu::stream());
        auto same = cudf::binary_operation(tableIds->view(), me, cudf::binary_operator::EQUAL,
            cudf::data_type{cudf::type_id::BOOL8}, gpu::stream());
        auto rowNumbers = cudf::sequence(ids.size(), cudf::numeric_scalar<int32_t>(0, true, gpu::stream()),
            cudf::numeric_scalar<int32_t>(1, true, gpu::stream()), gpu::stream());
        auto selected = cudf::apply_boolean_mask(cudf::table_view({rowNumbers->view(), ids}), same->view(), gpu::stream());
        auto inputKeys = reader.gather(tableId, selected->view().column(1), keyCols);
        // Every version of the table.
        std::vector<catalog::property_id_t> cols = keyCols;
        const auto numKeys = static_cast<cudf::size_type>(cols.size());
        cols.push_back(processor::ID_COLUMN);
        cols.push_back(vf.id);
        cols.push_back(vt.id);
        if (!property.empty()) {
            const auto* p = owner->findProperty(property);
            if (!p) {
                throw BinderException(std::string(fn) + ": " + owner->name + " has no property " + property + ".");
            }
            cols.push_back(p->id);
        }
        std::vector<std::unique_ptr<cudf::table>> segments;
        std::vector<cudf::table_view> views;
        for (uint32_t s = 0; s < reader.numSegments(tableId); ++s) {
            auto chunk = reader.readSegment(tableId, s, cols);
            if (chunk.numRows() > 0) {
                segments.push_back(std::move(chunk.table));
                views.push_back(segments.back()->view());
            }
        }
        if (views.empty()) {
            continue;
        }
        auto all = views.size() == 1 ? std::make_unique<cudf::table>(views[0], gpu::stream()) :
                                       cudf::concatenate(views, gpu::stream());
        std::vector<cudf::size_type> keyIdx(static_cast<size_t>(numKeys));
        std::iota(keyIdx.begin(), keyIdx.end(), 0);
        cudf::hash_join join(all->view().select(keyIdx), cudf::null_equality::UNEQUAL, gpu::stream());
        auto [probeIdx, buildIdx] = join.inner_join(inputKeys.table->view(), {}, gpu::stream());
        cudf::column_view probeMap(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(probeIdx->size()),
            probeIdx->data(), nullptr, 0);
        cudf::column_view buildMap(cudf::data_type{cudf::type_id::INT32}, static_cast<cudf::size_type>(buildIdx->size()),
            buildIdx->data(), nullptr, 0);
        auto rows = cudf::gather(cudf::table_view({selected->view().column(0)}), probeMap, cudf::out_of_bounds_policy::DONT_CHECK,
            gpu::stream());
        auto versions = cudf::gather(all->view(), buildMap, cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream());
        // A version with a NULL start is never valid (V20): it has no instant to report, as the
        // MATCH path gives it none (W6).
        if (versions->view().column(numKeys + 1).null_count() > 0) {
            std::vector<cudf::column_view> withRows{rows->view().column(0)};
            for (auto c : versions->view()) {
                withRows.push_back(c);
            }
            auto valid = cudf::is_valid(versions->view().column(numKeys + 1), gpu::stream());
            auto kept = cudf::apply_boolean_mask(cudf::table_view(withRows), valid->view(), gpu::stream());
            auto cols = kept->release();
            std::vector<std::unique_ptr<cudf::column>> rowCol;
            rowCol.push_back(std::move(cols[0]));
            rows = std::make_unique<cudf::table>(std::move(rowCol));
            cols.erase(cols.begin());
            versions = std::make_unique<cudf::table>(std::move(cols));
        }
        auto vv = versions->view();
        std::vector<std::unique_ptr<cudf::column>> partCols;
        partCols.push_back(std::move(rows->release()[0]));
        partCols.push_back(unitColumn(vv.column(numKeys + 1), vf.type, INT64_MIN));
        partCols.push_back(unitColumn(vv.column(numKeys + 2), vf.type, INT64_MAX));
        partCols.push_back(std::make_unique<cudf::column>(vv.column(numKeys), gpu::stream()));
        if (!property.empty()) {
            partCols.push_back(std::make_unique<cudf::column>(vv.column(numKeys + 3), gpu::stream()));
        }
        parts.push_back(std::make_unique<cudf::table>(std::move(partCols)));
    }
    if (parts.empty()) {
        out.row = cudf::make_empty_column(cudf::type_id::INT32);
        out.start = cudf::make_empty_column(cudf::type_id::INT64);
        out.end = cudf::make_empty_column(cudf::type_id::INT64);
        out.id = cudf::make_empty_column(cudf::type_id::INT64);
        return out;
    }
    std::vector<cudf::table_view> views;
    for (const auto& p : parts) {
        views.push_back(p->view());
    }
    auto whole = views.size() == 1 ? std::move(parts[0]) : cudf::concatenate(views, gpu::stream());
    auto wv = whole->view();
    auto order = cudf::sorted_order(wv.select({0, 1}), {cudf::order::ASCENDING, cudf::order::ASCENDING},
        {cudf::null_order::AFTER, cudf::null_order::AFTER}, gpu::stream());
    auto sorted = cudf::gather(wv, order->view(), cudf::out_of_bounds_policy::DONT_CHECK, gpu::stream())->release();
    out.row = std::move(sorted[0]);
    out.start = std::move(sorted[1]);
    out.end = std::move(sorted[2]);
    out.id = std::move(sorted[3]);
    if (sorted.size() > 4) {
        out.value = std::move(sorted[4]);
    }
    return out;
}

// LIST offsets from the sorted row column: one list per input row.
std::unique_ptr<cudf::column> listOffsets(cudf::column_view sortedRows, cudf::size_type rows) {
    auto offsets = deviceVector<int32_t>(rows + 1);
    const int32_t* r = sortedRows.data<int32_t>();
    thrust::lower_bound(policy(), r, r + sortedRows.size(), thrust::make_counting_iterator<int32_t>(0),
        thrust::make_counting_iterator<int32_t>(rows + 1), offsets.begin());
    return fixed(cudf::type_id::INT32, std::move(offsets));
}

std::pair<rmm::device_buffer, cudf::size_type> idsMask(cudf::column_view ids) {
    if (!ids.nullable()) {
        return {rmm::device_buffer{}, 0};
    }
    return {cudf::copy_bitmask(ids), ids.null_count()};
}

std::unique_ptr<cudf::column> history(cudf::column_view ids, const LogicalType& resultType, const ExecContext& c) {
    const auto& reader = readerOf(c, "HISTORY");
    auto v = versionsOf(reader, ids, "", "HISTORY");
    auto mask = idsMask(ids);
    auto lists = cudf::make_lists_column(ids.size(), listOffsets(v.row->view(), ids.size()), std::move(v.id), mask.second,
        std::move(mask.first));
    const auto& element = resultType.childType();
    const bool rel = element.id() == TypeID::REL;
    auto tables = tablesIn(ids);
    std::vector<std::string> labels;
    for (const auto* t : reader.catalog().tables()) {
        if (rel != t->isRel()) {
            continue;
        }
        if (t->isNode()) {
            labels.resize(std::max<size_t>(labels.size(), t->id + 1));
            labels[t->id] = t->name;
        } else {
            for (const auto& conn : t->connections) {
                labels.resize(std::max<size_t>(labels.size(), conn.id + 1));
                labels[conn.id] = t->name;
            }
        }
    }
    return processor::entityLists(reader, lists->view(), tables, element, rel, labels);
}

// The value of each row's version valid at its time; NULL where none.
std::unique_ptr<cudf::column> valueAt(cudf::column_view ids, const std::string& property, cudf::column_view times,
    const LogicalType& timeType, const LogicalType& valueType, const ExecContext& c) {
    auto v = versionsOf(readerOf(c, "VALUE_AT"), ids, property, "VALUE_AT");
    const auto rows = ids.size();
    if (v.row->size() == 0) {
        return processor::makeColumn(std::vector<Value>(rows, Value::null(valueType)), valueType);
    }
    auto t = timeUnits(times, timeType, INT64_MIN);
    auto pick = deviceVector<int32_t>(rows);
    const auto outside = static_cast<int32_t>(v.row->size());
    thrust::fill(policy(), pick.begin(), pick.end(), outside);
    const int32_t* r = v.row->view().data<int32_t>();
    const int64_t* s = v.start->view().data<int64_t>();
    const int64_t* e = v.end->view().data<int64_t>();
    const int64_t* tp = t.data();
    const cudf::bitmask_type* tm = times.nullable() ? times.null_mask() : nullptr;
    const auto to = times.offset();
    int32_t* p = pick.data();
    thrust::for_each_n(policy(), counting(), v.row->size(), [=] __device__(int64_t i) {
        const auto row = r[i];
        const bool known = !tm || cudf::bit_is_set(tm, to + row);
        if (known && s[i] <= tp[row] && tp[row] < e[i]) {
            p[row] = static_cast<int32_t>(i);
        }
    });
    cudf::column_view map(cudf::data_type{cudf::type_id::INT32}, rows, pick.data(), nullptr, 0);
    auto out = cudf::gather(cudf::table_view({v.value->view()}), map, cudf::out_of_bounds_policy::NULLIFY, gpu::stream());
    return std::move(out->release()[0]);
}

// A PERIOD column from the versions' bounds; DATE bounds become midnights (temporal/period.h).
std::unique_ptr<cudf::column> periodsOf(cudf::column_view start, cudf::column_view end, const LogicalType& timeType) {
    const int64_t scale = timeType.id() == TypeID::DATE ? int64_t{86'400'000'000} : 1;
    const auto n = start.size();
    auto so = deviceVector<int64_t>(n), eo = deviceVector<int64_t>(n);
    const int64_t* sp = start.data<int64_t>();
    const int64_t* ep = end.data<int64_t>();
    int64_t* s = so.data();
    int64_t* e = eo.data();
    thrust::for_each_n(policy(), counting(), n, [=] __device__(int64_t i) {
        s[i] = sp[i] * scale;
        e[i] = ep[i] == INT64_MAX ? INT64_MAX : ep[i] * scale;
    });
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(fixed(cudf::type_id::TIMESTAMP_MICROSECONDS, std::move(so)));
    children.push_back(fixed(cudf::type_id::TIMESTAMP_MICROSECONDS, std::move(eo)));
    return cudf::make_structs_column(n, std::move(children), 0, rmm::device_buffer{}, gpu::stream());
}

// LIST<STRUCT(valid PERIOD, value)> ordered by start.
std::unique_ptr<cudf::column> propertyHistory(cudf::column_view ids, const std::string& property, const ExecContext& c) {
    auto v = versionsOf(readerOf(c, "PROPERTY_HISTORY"), ids, property, "PROPERTY_HISTORY");
    auto mask = idsMask(ids);
    if (v.row->size() == 0) {
        return processor::makeColumn(std::vector<Value>(ids.size(), Value::nested(c.resultType(), {})), c.resultType());
    }
    auto offsets = listOffsets(v.row->view(), ids.size());
    std::vector<std::unique_ptr<cudf::column>> fields;
    const auto m = v.row->size();
    fields.push_back(periodsOf(v.start->view(), v.end->view(), v.timeType));
    fields.push_back(std::move(v.value));
    auto child = cudf::make_structs_column(m, std::move(fields), 0, rmm::device_buffer{}, gpu::stream());
    return cudf::make_lists_column(ids.size(), std::move(offsets), std::move(child), mask.second, std::move(mask.first));
}

// LIST<STRUCT(t, value)>: t = from, from + step, ... < to; the value of the version valid at t
// (binary search in the row's sorted versions), NULL where none.
std::unique_ptr<cudf::column> propertySeries(cudf::column_view ids, const std::string& property, cudf::column_view from,
    cudf::column_view to, cudf::column_view step, const LogicalType& timeType, const LogicalType& elementType,
    const ExecContext& c) {
    auto v = versionsOf(readerOf(c, "PROPERTY_SERIES"), ids, property, "PROPERTY_SERIES");
    const auto rows = ids.size();
    auto fromU = timeUnits(from, timeType, 0), toU = timeUnits(to, timeType, 0), stepU = timeUnits(step, timeType, 0);
    auto offsets = deviceVector<int32_t>(rows + 1);
    const int64_t* fp = fromU.data();
    const int64_t* tp = toU.data();
    const int64_t* sp = stepU.data();
    int32_t* off = offsets.data();
    auto bad = deviceVector<int32_t>(1);
    int32_t* badFlag = bad.data();
    thrust::fill(policy(), bad.begin(), bad.end(), 0);
    constexpr int64_t maxSamples = int64_t{1} << 24;
    thrust::for_each_n(policy(), counting(), rows + 1, [=] __device__(int64_t i) {
        if (i == rows) {
            off[i] = 0;
            return;
        }
        if (sp[i] <= 0) {
            *badFlag = 1;
            off[i] = 0;
            return;
        }
        const __int128 span = static_cast<__int128>(tp[i]) - fp[i];
        const int64_t count = span <= 0 ? 0 : static_cast<int64_t>((span + sp[i] - 1) / sp[i]);
        if (count > maxSamples) {
            *badFlag = 1;
            off[i] = 0;
            return;
        }
        off[i] = static_cast<int32_t>(count);
    });
    if (detail::readValue(badFlag) != 0) {
        throw RuntimeException("PROPERTY_SERIES: the step must be positive, with at most 2^24 samples per row.");
    }
    thrust::exclusive_scan(policy(), offsets.begin(), offsets.end(), offsets.begin());
    const int32_t total = detail::readValue(off + rows);
    auto times = deviceVector<int64_t>(total);
    auto pick = deviceVector<int32_t>(total);
    auto rowOffsets = listOffsets(v.row->view(), rows);
    const int32_t* ro = rowOffsets->view().data<int32_t>();
    const int64_t* s = v.row->size() ? v.start->view().data<int64_t>() : nullptr;
    const int64_t* e = v.row->size() ? v.end->view().data<int64_t>() : nullptr;
    const int32_t outside = v.row->size();
    int64_t* to2 = times.data();
    int32_t* p = pick.data();
    thrust::for_each_n(policy(), counting(), rows, [=] __device__(int64_t i) {
        for (int32_t j = off[i]; j < off[i + 1]; ++j) {
            const int64_t t = fp[i] + sp[i] * (j - off[i]);
            to2[j] = t;
            // Last version with start <= t.
            int32_t lo = ro[i], hi = ro[i + 1];
            while (lo < hi) {
                const int32_t mid = lo + (hi - lo) / 2;
                if (s[mid] <= t) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            p[j] = lo > ro[i] && t < e[lo - 1] ? lo - 1 : outside;
        }
    });
    auto mask = idsMask(ids);
    std::vector<std::unique_ptr<cudf::column>> fields;
    auto tColumn = fixed(cudf::type_id::INT64, std::move(times));
    if (timeType.id() == TypeID::INT64) {
        fields.push_back(std::move(tColumn));
    } else {
        fields.push_back(timeValues(tColumn->view(), timeType));
    }
    const auto& valueType = *elementType.fields()[1].type;
    if (v.row->size() == 0) {
        fields.push_back(processor::makeColumn(std::vector<Value>(total, Value::null(valueType)), valueType));
    } else {
        cudf::column_view map(cudf::data_type{cudf::type_id::INT32}, total, pick.data(), nullptr, 0);
        auto values = cudf::gather(cudf::table_view({v.value->view()}), map, cudf::out_of_bounds_policy::NULLIFY, gpu::stream());
        fields.push_back(std::move(values->release()[0]));
    }
    auto child = cudf::make_structs_column(total, std::move(fields), 0, rmm::device_buffer{}, gpu::stream());
    auto offsetColumn = fixed(cudf::type_id::INT32, std::move(offsets));
    return cudf::make_lists_column(rows, std::move(offsetColumn), std::move(child), mask.second, std::move(mask.first));
}

using Args = std::vector<Operand>;

// Name of the property from a constant STRING argument.
std::string constantString(Args& a, size_t i) {
    return a[i].value().str();
}

[[maybe_unused]] const bool registered = [] {
    auto& r = FunctionRegistry::instance();
    // _HISTORY(NULL of LIST<NODE|REL>, ids)
    {
        ScalarFunction f;
        f.name = "_HISTORY";
        f.params = {TypeID::ANY, TypeID::INTERNAL_ID};
        f.flags = FN_SPECIAL_NULLS;
        f.bind = [](const std::vector<ExprPtr>& a) { return BindResult{{a[0]->type, a[1]->type}, a[0]->type, nullptr}; };
        f.exec = [](Args& a, const ExecContext& c) { return history(a[1].materialize(c.numRows), c.resultType(), c); };
        r.addScalar(std::move(f));
    }
    // _VALUE_AT(NULL of T, ids, 'property', t)
    {
        ScalarFunction f;
        f.name = "_VALUE_AT";
        f.params = {TypeID::ANY, TypeID::INTERNAL_ID, TypeID::STRING, TypeID::ANY};
        f.flags = FN_SPECIAL_NULLS;
        f.bind = [](const std::vector<ExprPtr>& a) {
            return BindResult{{a[0]->type, a[1]->type, a[2]->type, a[3]->type}, a[0]->type, nullptr};
        };
        f.exec = [](Args& a, const ExecContext& c) {
            return valueAt(a[1].materialize(c.numRows), constantString(a, 2), a[3].materialize(c.numRows), a[3].type(),
                c.resultType(), c);
        };
        r.addScalar(std::move(f));
    }
    // _PROPERTY_HISTORY(NULL of LIST<STRUCT(valid, value)>, ids, 'property')
    {
        ScalarFunction f;
        f.name = "_PROPERTY_HISTORY";
        f.params = {TypeID::ANY, TypeID::INTERNAL_ID, TypeID::STRING};
        f.flags = FN_SPECIAL_NULLS;
        f.bind = [](const std::vector<ExprPtr>& a) { return BindResult{{a[0]->type, a[1]->type, a[2]->type}, a[0]->type, nullptr}; };
        f.exec = [](Args& a, const ExecContext& c) {
            return propertyHistory(a[1].materialize(c.numRows), constantString(a, 2), c);
        };
        r.addScalar(std::move(f));
    }
    // _PROPERTY_SERIES(NULL of LIST<STRUCT(t, value)>, ids, 'property', from, to, step)
    {
        ScalarFunction f;
        f.name = "_PROPERTY_SERIES";
        f.params = {TypeID::ANY, TypeID::INTERNAL_ID, TypeID::STRING, TypeID::ANY, TypeID::ANY, TypeID::ANY};
        f.flags = FN_SPECIAL_NULLS | FN_MAY_THROW;
        f.bind = [](const std::vector<ExprPtr>& a) {
            std::vector<LogicalType> types;
            for (const auto& x : a) {
                types.push_back(x->type);
            }
            return BindResult{std::move(types), a[0]->type, nullptr};
        };
        f.exec = [](Args& a, const ExecContext& c) {
            return propertySeries(a[1].materialize(c.numRows), constantString(a, 2), a[3].materialize(c.numRows),
                a[4].materialize(c.numRows), a[5].materialize(c.numRows), a[3].type(), c.resultType().childType(), c);
        };
        r.addScalar(std::move(f));
    }
    return true;
}();

} // namespace

} // namespace creekdb::temporal
