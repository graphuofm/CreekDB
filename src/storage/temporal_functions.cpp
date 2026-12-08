// Table functions of the temporal storage rows (owner: tstorage): SHOW_TEMPORAL_TABLES (TD-12),
// TEMPORAL_STATS (TK-10), and the statistics themselves.
#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/reduction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/binaryop.hpp>

#include "common/datetime.h"
#include "common/gpu.h"
#include "creekdb/exception.h"
#include "processor/chunk_util.h"
#include "processor/exec_context.h"
#include "processor/graph_reader.h"
#include "processor/table_function.h"
#include "storage/buffer_manager.h"
#include "storage/column_util.h"
#include "storage/storage_manager.h"
#include "storage/table_data.h"
#include "storage/table_ops.h"
#include "storage/temporal_store.h"
#include "storage/transaction.h"

namespace creekdb::storage {

// A time column as INT64: same bits for the 64-bit kinds, widened for days and smaller integers.
std::unique_ptr<cudf::column> timeAsInt64(const cudf::column_view& c) {
    auto mr = gpu::memoryResource();
    if (cudf::size_of(c.type()) == 8) {
        cudf::column_view bits(cudf::data_type{cudf::type_id::INT64}, c.size(), c.head(), c.null_mask(), c.null_count(),
            c.offset());
        return std::make_unique<cudf::column>(bits, gpu::stream(), mr);
    }
    cudf::data_type rep = cudf::size_of(c.type()) == 4 ? cudf::data_type{cudf::type_id::INT32}
                          : cudf::size_of(c.type()) == 2 ? cudf::data_type{cudf::type_id::INT16}
                                                         : cudf::data_type{cudf::type_id::INT8};
    cudf::column_view bits(rep, c.size(), c.head(), c.null_mask(), c.null_count(), c.offset());
    return cudf::cast(bits, cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr);
}

namespace {

using processor::BoundTableFunction;
using processor::Schema;
using processor::TableFunction;
using processor::TableFunctionContext;

Value text(const std::string& s) {
    return Value(s);
}

std::vector<int64_t> toHost(const cudf::column_view& c) {
    return int64ToHost(c);
}

BoundTableFunction bindTemporalStats(const std::vector<Value>& args, const TableFunctionContext& ctx) {
    const auto* t = ctx.catalog->findTable(args[0].isNull() ? std::string() : args[0].str());
    if (!t) {
        throw BinderException("TEMPORAL_STATS: table " + (args[0].isNull() ? std::string("NULL") : args[0].str()) +
                              " does not exist.");
    }
    if (!t->temporal.isTemporal()) {
        throw BinderException("TEMPORAL_STATS: " + t->name + " has no time columns.");
    }
    int buckets = 64;
    if (args.size() > 1 && !args[1].isNull()) {
        // G-6: type and range before the cast; memory grows with the number of buckets.
        if (args[1].type().id() != TypeID::INT64) {
            throw BinderException("TEMPORAL_STATS: the number of buckets must be an INT64.");
        }
        const int64_t wanted = args[1].get<int64_t>();
        if (wanted <= 0 || wanted > 4096) {
            throw BinderException("TEMPORAL_STATS: the number of buckets must be between 1 and 4096.");
        }
        buckets = static_cast<int>(wanted);
    }
    LogicalType timeType(TypeID::INT64);
    if (t->temporal.hasEventTime()) {
        timeType = t->findProperty(t->temporal.eventTime)->type;
    } else if (t->temporal.hasValidTime()) {
        timeType = t->findProperty(t->temporal.validFrom)->type;
    }
    Schema s;
    s.add("metric", TypeID::STRING);
    s.add("bucket_start", timeType);
    s.add("bucket_end", timeType);
    s.add("lo", TypeID::INT64);
    s.add("hi", TypeID::INT64);
    s.add("count", TypeID::INT64);
    std::vector<catalog::table_id_t> ids;
    if (t->isNode()) {
        ids.push_back(t->id);
    } else {
        for (auto& c : t->connections) {
            ids.push_back(c.id);
        }
    }
    BoundTableFunction b;
    b.name = "TEMPORAL_STATS";
    b.schema = s;
    b.produce = [s, ids, buckets, timeType](processor::ExecContext& ctx) {
        auto timeValue = [&](int64_t v) {
            switch (timeType.id()) {
            case TypeID::INT8: return Value::fixed(timeType, static_cast<int8_t>(v));
            case TypeID::INT16: return Value::fixed(timeType, static_cast<int16_t>(v));
            case TypeID::INT32:
            case TypeID::DATE: return Value::fixed(timeType, static_cast<int32_t>(v));
            case TypeID::UINT8: return Value::fixed(timeType, static_cast<uint8_t>(v));
            case TypeID::UINT16: return Value::fixed(timeType, static_cast<uint16_t>(v));
            case TypeID::UINT32: return Value::fixed(timeType, static_cast<uint32_t>(v));
            default: return Value::fixed(timeType, v);
            }
        };
        std::vector<std::vector<Value>> rows;
        auto nullTime = Value::null(timeType);
        auto nullInt = Value::null(TypeID::INT64);
        for (auto id : ids) {
            auto stats = ctx.transaction->temporalStatistics(id, buckets);
            if (stats.hasTime) {
                for (size_t i = 0; i < stats.bucketRows.size(); i++) {
                    auto start = stats.minTime + static_cast<int64_t>(i) * stats.bucketWidth;
                    rows.push_back({text("rows_per_bucket"), timeValue(start), timeValue(start + stats.bucketWidth), nullInt,
                        nullInt, Value(stats.bucketRows[i])});
                }
                for (size_t b = 0; b < stats.rateHistogram.size(); b++) {
                    if (stats.rateHistogram[b] > 0) {
                        rows.push_back({text("event_rate"), nullTime, nullTime, Value(int64_t{1} << b),
                            Value(int64_t{2} << b), Value(stats.rateHistogram[b])});
                    }
                }
            }
            for (auto& [versions, entities] : stats.versionsPerEntity) {
                rows.push_back({text("versions_per_entity"), nullTime, nullTime, Value(versions), Value(versions),
                    Value(entities)});
            }
        }
        return processor::chunkFromRows(s, rows);
    };
    return b;
}

BoundTableFunction bindShowTemporalTables(const std::vector<Value>&, const TableFunctionContext& ctx) {
    Schema s;
    s.add("name", TypeID::STRING);
    s.add("type", TypeID::STRING);
    s.add("event time", TypeID::STRING);
    s.add("valid from", TypeID::STRING);
    s.add("valid to", TypeID::STRING);
    s.add("without overlaps", TypeID::BOOL);
    s.add("temporal integrity", TypeID::BOOL);
    s.add("system versioning", TypeID::BOOL);
    s.add("history retention", TypeID::STRING);
    std::vector<std::vector<Value>> rows;
    for (const auto* t : ctx.catalog->tables()) {
        const auto& d = t->temporal;
        if (!d.isTemporal()) {
            continue;
        }
        auto name = [&](catalog::property_id_t id) {
            auto p = t->findProperty(id);
            return p ? p->name : std::string();
        };
        std::string retention;
        if (d.historyRetention) {
            retention = datetime::formatInterval(d.historyRetention->months, d.historyRetention->days,
                d.historyRetention->micros);
        }
        rows.push_back({text(t->name), text(t->isNode() ? "NODE" : "REL"), text(name(d.eventTime)),
            text(name(d.validFrom)), text(name(d.validTo)), Value(d.withoutOverlaps),
            Value(d.enforceReferentialIntegrity), Value(d.systemVersioning), text(retention)});
    }
    return processor::constantTableFunction("SHOW_TEMPORAL_TABLES", std::move(s), std::move(rows));
}

[[maybe_unused]] const bool registered = [] {
    // Both read only this database's catalog and tables: allowed on restricted connections.
    TableFunction show{"SHOW_TEMPORAL_TABLES", 0, 0, bindShowTemporalTables};
    show.restrictedSafe = true;
    processor::registerTableFunction(std::move(show));
    TableFunction stats{"TEMPORAL_STATS", 1, 2, bindTemporalStats};
    stats.restrictedSafe = true;
    processor::registerTableFunction(std::move(stats));
    return true;
}();

} // namespace

void Transaction::evictEventsOlderThan(table_id_t table, int64_t time) const {
    tableData(table); // throws for a table without data
    manager_.evictEventsOlderThan(*state_, table, time);
}

TemporalTableStatistics Transaction::temporalStatistics(table_id_t table, int numBuckets) const {
    auto& data = tableData(table);
    {
        std::lock_guard lock(data.cacheMutex);
        auto it = data.temporalStatistics.find(numBuckets);
        if (it != data.temporalStatistics.end()) {
            return it->second;
        }
    }
    auto mr = gpu::memoryResource();
    auto& entry = entryOf(catalog(), table);
    auto& t = entry.temporal;
    TemporalTableStatistics stats;
    auto timeProperty = t.hasEventTime() ? t.eventTime : t.validFrom;
    if (timeProperty != catalog::INVALID_PROPERTY_ID) {
        // The range from the zone maps, then one group-by per segment: GPU memory stays at a segment.
        std::optional<int64_t> lo, hi;
        auto bits = [&](const Value& v) -> int64_t {
            switch (v.type().id()) {
            case TypeID::INT8: return v.get<int8_t>();
            case TypeID::INT16: return v.get<int16_t>();
            case TypeID::INT32:
            case TypeID::DATE: return v.get<int32_t>();
            case TypeID::UINT8: return v.get<uint8_t>();
            case TypeID::UINT16: return v.get<uint16_t>();
            case TypeID::UINT32: return v.get<uint32_t>();
            default: return v.get<int64_t>();
            }
        };
        for (auto& seg : data.segments) {
            auto s = seg->column(timeProperty).stats();
            if (!s.min.isNull()) {
                lo = lo ? std::min(*lo, bits(s.min)) : bits(s.min);
                hi = hi ? std::max(*hi, bits(s.max)) : bits(s.max);
            }
        }
        if (lo) {
            stats.hasTime = true;
            stats.minTime = *lo;
            stats.maxTime = *hi;
            // Wide enough that (max - min) / width < numBuckets, in 128 bits for the sentinels.
            auto span = static_cast<unsigned __int128>(static_cast<__int128>(*hi) - static_cast<__int128>(*lo));
            stats.bucketWidth = static_cast<int64_t>(span / static_cast<unsigned __int128>(numBuckets) + 1);
            stats.bucketRows.assign(static_cast<size_t>(numBuckets), 0);
            for (uint32_t s = 0; s < data.segments.size(); s++) {
                auto rows = readSegmentRows(entry, data, s, {timeProperty});
                auto times = timeAsInt64(rows.table->view().column(0));
                cudf::numeric_scalar<int64_t> base(*lo, true, gpu::stream(), mr);
                auto shifted = cudf::binary_operation(*times, base, cudf::binary_operator::SUB,
                    cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr);
                cudf::numeric_scalar<int64_t> width(stats.bucketWidth, true, gpu::stream(), mr);
                auto bucket = cudf::binary_operation(*shifted, width, cudf::binary_operator::DIV,
                    cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr);
                cudf::groupby::groupby groups(cudf::table_view({bucket->view()}), cudf::null_policy::EXCLUDE);
                std::vector<cudf::groupby::aggregation_request> requests(1);
                requests[0].values = bucket->view();
                requests[0].aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
                auto [keys, results] = groups.aggregate(requests, gpu::stream(), mr);
                auto counts = cudf::cast(results[0].results[0]->view(), cudf::data_type{cudf::type_id::INT64},
                    gpu::stream(), mr);
                auto k = toHost(keys->view().column(0));
                auto c = toHost(counts->view());
                for (size_t i = 0; i < k.size(); i++) {
                    stats.bucketRows[static_cast<size_t>(k[i])] += c[i];
                }
            }
            for (auto rows : stats.bucketRows) {
                if (rows > 0) {
                    size_t b = 0;
                    while ((int64_t{2} << b) <= rows) {
                        b++;
                    }
                    if (stats.rateHistogram.size() <= b) {
                        stats.rateHistogram.resize(b + 1, 0);
                    }
                    stats.rateHistogram[b]++;
                }
            }
        }
    }
    auto addVersions = [&](const cudf::column_view& versions) {
        // versions -> entities
        cudf::groupby::groupby groups(cudf::table_view({versions}), cudf::null_policy::EXCLUDE);
        std::vector<cudf::groupby::aggregation_request> requests(1);
        requests[0].values = versions;
        requests[0].aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
        auto [keys, results] = groups.aggregate(requests, gpu::stream(), mr);
        auto counts = cudf::cast(results[0].results[0]->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr);
        auto k = toHost(keys->view().column(0));
        auto c = toHost(counts->view());
        for (size_t i = 0; i < k.size(); i++) {
            stats.versionsPerEntity[k[i]] += c[i];
        }
    };
    if (t.withoutOverlaps) {
        // Versions of a key: from the index, already sorted by key.
        auto index = primaryKeyIndex(entry, data);
        if (index->keys->size() > 0) {
            cudf::groupby::groupby groups(cudf::table_view({index->keys->view()}), cudf::null_policy::EXCLUDE, cudf::sorted::YES);
            std::vector<cudf::groupby::aggregation_request> requests(1);
            requests[0].values = index->keys->view();
            requests[0].aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
            auto [keys, results] = groups.aggregate(requests, gpu::stream(), mr);
            auto counts = cudf::cast(results[0].results[0]->view(), cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr);
            addVersions(counts->view());
        }
    } else if (t.systemVersioning) {
        for (uint32_t s = 0; s < data.segments.size(); s++) {
            auto rows = readSegmentRows(entry, data, s, {TX_VERSION_COLUMN});
            cudf::numeric_scalar<int64_t> one(1, true, gpu::stream(), mr);
            auto versions = cudf::binary_operation(rows.table->view().column(0), one, cudf::binary_operator::ADD,
                cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr);
            addVersions(versions->view());
        }
    }
    std::lock_guard lock(data.cacheMutex);
    data.temporalStatistics[numBuckets] = stats;
    return stats;
}

} // namespace creekdb::storage
