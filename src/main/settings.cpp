#include "main/settings.h"

#include <algorithm>
#include <cctype>
#include <set>
#include <thread>

#include "creekdb/exception.h"

namespace creekdb::main {

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::string upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::toupper(c); });
    return s;
}

Value b(bool v) {
    return Value(v);
}
Value i(int64_t v) {
    return Value(v);
}
Value s(const char* v) {
    return Value(v);
}

} // namespace

const std::vector<SettingDefinition>& settingDefinitions() {
    static const std::vector<SettingDefinition> defs = {
        // CFG-01..CFG-11: as in the reference
        {"threads", TypeID::INT64, i(std::max(1u, std::thread::hardware_concurrency())),
            "host worker threads, i.e. the file I/O pool (row work is on the GPU)"},
        {"timeout", TypeID::INT64, i(0), "query timeout in milliseconds; 0 = none"},
        {"var_length_extend_max_depth", TypeID::INT64, i(30),
            "upper bound of variable-length relationships without one"},
        {"enable_semi_mask", TypeID::BOOL, b(true), "semi-mask optimization"},
        {"enable_zone_map", TypeID::BOOL, b(true), "zone-map pruning of scans"},
        {"home_directory", TypeID::STRING, s(""), "~ in file paths"},
        {"file_search_path", TypeID::STRING, s(""), "directories searched for relative paths"},
        {"progress_bar", TypeID::BOOL, b(false), "CLI progress bar"},
        {"checkpoint_threshold", TypeID::INT64, i(int64_t{16} << 20), "WAL bytes before an automatic checkpoint"},
        {"auto_checkpoint", TypeID::BOOL, b(true), "checkpoint automatically"},
        {"force_checkpoint_on_close", TypeID::BOOL, b(true), "checkpoint when the database closes"},
        {"warning_limit", TypeID::INT64, i(8192), "warnings kept per COPY"},
        {"spill_to_disk", TypeID::BOOL, b(true), "spill to disk during COPY"},
        // F-18, D-20, G-14
        {"spill_max_bytes", TypeID::INT64, i(int64_t{64} << 30),
            "bytes the database may hold in spill files on disk; past it a chunk with no other copy stays where it is, and a load fails with an error when the device cache cannot make room otherwise; 0 = no limit; for the database"},
        {"recursive_pattern_semantic", TypeID::STRING, s("WALK"),
            "default path semantics: WALK, TRAIL or ACYCLIC"},
        {"recursive_pattern_factor", TypeID::INT64, i(100), "cost factor of recursive patterns"},
        {"sparse_frontier_threshold", TypeID::INT64, i(1000), "sparse / dense frontier switch"},
        {"enable_plan_optimizer", TypeID::BOOL, b(true), "plan optimizer"},
        {"enable_internal_catalog", TypeID::BOOL, b(false),
            "SHOW_SEQUENCES also lists the internal sequences of SERIAL columns"},
        {"disable_map_key_check", TypeID::BOOL, b(true), "skip MAP key uniqueness checks"},
        {"debug_enable_multi_writes", TypeID::BOOL, b(false),
            "write statements wait for the active writer instead of failing"},
        // KERN-B8, G-8
        {"write_wait_timeout", TypeID::INT64, i(5000),
            "milliseconds a write outside an explicit transaction, or BEGIN TRANSACTION, waits for the active writer, and an auto-commit write runs again after a write conflict, before it fails; the statement's timeout also counts; 0 = fail at once"},
        {"idle_in_transaction_timeout", TypeID::INT64, i(60000),
            "an explicit write transaction that runs no statement for this many milliseconds is rolled back, releasing the writer, and its next statement fails; 0 = never; for the database"},
        // CW-01, CW-04 (guide/14)
        {"cpu_write_threshold", TypeID::INT64, i(64),
            "auto-commit write statements found by primary key that touch fewer rows than this run on the CPU against the host delta, many at once; 0 = every write on the GPU"},
        {"delta_merge_interval_ms", TypeID::INT64, i(5),
            "how often the database folds CPU writes into the GPU columns (milliseconds); 0 = only when a GPU query, GPU write or checkpoint needs it"},
        {"delta_max_unmerged_rows", TypeID::INT64, i(1 << 20),
            "rows CPU writes may hold in host memory before they are folded into the GPU columns; at the limit a small write merges first, or runs on the GPU when that fails; for the database"},
        {"cpu_write_index_rows", TypeID::INT64, i(1 << 25),
            "node tables with more rows than this get no host key index (about 150 bytes a row): their small writes run on the GPU; for the database"},
        // CFG-30..CFG-37: GPU and temporal settings
        {"gpu_devices", TypeID::STRING, s("0"),
            "GPUs, comma-separated: the database's own (SystemConfig::gpuDevice) first; scan pipelines also run on the others, a device may repeat"},
        {"gpu_memory_limit", TypeID::INT64, i(0),
            "device bytes for the segment cache, and for each blocking operator (join build, sort, DISTINCT) before it spills to host memory; 0 = half of the database's device memory for the cache, a quarter of what is free for an operator"},
        {"device_placement", TypeID::STRING, s("AUTO"), "AUTO or GPU: every operator runs on the GPU"},
        {"gpu_batch_window_ms", TypeID::INT64, i(0), "cross-query batching window"},
        {"gpu_max_batch", TypeID::INT64, i(65536), "largest cross-query batch"},
        {"gpu_jit", TypeID::BOOL, b(true), "fused expression kernels"},
        {"gpu_jit_threshold", TypeID::INT64, i(int64_t{1} << 31),
            "row-operators an expression shape processes before it is compiled; 0 = at first use"},
        {"enable_wcoj", TypeID::BOOL, b(true), "intersect adjacency lists for cyclic patterns"},
        {"gpu_streams", TypeID::INT64, i(1), "CUDA streams a query's scan pipelines run on, one morsel at a time"},
        {"gpu_max_concurrent_queries", TypeID::INT64, i(16), "queries of this process running at once; the others wait"},
        {"enable_factorization", TypeID::BOOL, b(true),
            "keep intermediate results unexpanded (selection vectors, segments)"},
        {"gpu_deterministic", TypeID::BOOL, b(false), "bit-identical results across runs"},
        {"valid_time", TypeID::STRING, s(""), "session valid-time snapshot; empty = now"},
        {"timezone", TypeID::STRING, s("UTC"), "session time zone"},
        {"history_retention", TypeID::STRING, s(""), "default history retention"},
        // AP-23
        {"log_level", TypeID::STRING, s("warn"),
            "what the process logs: trace, debug, info, warn, error, off; for the whole process"},
        // OPS-04: query history and slow-query log (main/query_log.h)
        {"query_history_size", TypeID::INT64, i(1024),
            "statements of the database kept in memory for CALL QUERY_HISTORY(); 0 = none"},
        {"slow_query_threshold_ms", TypeID::INT64, i(-1),
            "statements taking at least this many milliseconds are slow: marked in QUERY_HISTORY and written to slow_query_log; -1 = none, 0 = every statement"},
        {"slow_query_log", TypeID::STRING, s(""),
            "JSON Lines file of slow statements, rotated to <file>.1 at CREEKDB_SLOW_QUERY_LOG_MAX_MB; empty = none"},
        // OPS-06: resource management (storage/memory_governor.h, gpu::QueryMemoryAccount)
        {"query_memory_quota", TypeID::INT64, i(0),
            "device bytes one statement may hold; it starts when the quotas of the running statements and its own fit the device limit, and fails when it needs more; 0 = none"},
        {"query_priority", TypeID::STRING, s("NORMAL"),
            "LOW, NORMAL or HIGH: a statement waiting to start (device memory, gpu_max_concurrent_queries) does not start while one of higher priority waits"},
        // OPS-05 (main/plan_cache.h)
        {"plan_cache_size", TypeID::INT64, i(256),
            "read-only statements of the database whose plans are kept for their next execution; 0 = none"},
    };
    return defs;
}

const SettingDefinition* findSetting(const std::string& name) {
    auto n = lower(name);
    for (const auto& d : settingDefinitions()) {
        if (d.name == n) {
            return &d;
        }
    }
    return nullptr;
}

bool isDatabaseSetting(const std::string& name) {
    static const std::set<std::string> names = {"threads", "checkpoint_threshold", "auto_checkpoint",
        "force_checkpoint_on_close", "spill_to_disk", "spill_max_bytes", "delta_merge_interval_ms", "delta_max_unmerged_rows",
        "cpu_write_index_rows", "idle_in_transaction_timeout", "gpu_memory_limit", "gpu_max_concurrent_queries", "log_level"};
    return names.count(lower(name)) != 0;
}

DatabaseSettings::DatabaseSettings() {
    for (const auto& d : settingDefinitions()) {
        if (isDatabaseSetting(d.name)) {
            values_[d.name] = d.defaultValue;
        }
    }
}

Settings::Settings(std::shared_ptr<DatabaseSettings> database) : database_(std::move(database)) {
    for (const auto& d : settingDefinitions()) {
        if (!database_ || !isDatabaseSetting(d.name)) {
            values_[d.name] = d.defaultValue;
        }
    }
}

static Value convert(const SettingDefinition& def, const Value& v) {
    if (v.isNull()) {
        throw BinderException("Setting " + def.name + " cannot be NULL.");
    }
    switch (def.type.id()) {
    case TypeID::BOOL:
        if (v.type().id() == TypeID::BOOL) {
            return v;
        }
        if (v.type().id() == TypeID::STRING) {
            auto t = lower(v.str());
            if (t == "true" || t == "false") {
                return Value(t == "true");
            }
        }
        break;
    case TypeID::INT64:
        if (v.type().isInteger()) {
            int64_t x = 0;
            switch (v.type().id()) {
            case TypeID::INT8: x = v.get<int8_t>(); break;
            case TypeID::INT16: x = v.get<int16_t>(); break;
            case TypeID::INT32: x = v.get<int32_t>(); break;
            case TypeID::UINT8: x = v.get<uint8_t>(); break;
            case TypeID::UINT16: x = v.get<uint16_t>(); break;
            case TypeID::UINT32: x = v.get<uint32_t>(); break;
            default: x = v.get<int64_t>(); break;
            }
            if (x < 0 && !(x == -1 && def.name == "slow_query_threshold_ms")) {
                throw BinderException("Setting " + def.name + " must not be negative.");
            }
            if (def.name == "threads" && x == 0) {
                throw BinderException("Setting threads must be at least 1.");
            }
            return Value(x);
        }
        break;
    case TypeID::STRING:
        if (v.type().id() == TypeID::STRING) {
            if (def.name == "recursive_pattern_semantic") {
                auto t = upper(v.str());
                if (t != "WALK" && t != "TRAIL" && t != "ACYCLIC") {
                    throw BinderException("Invalid recursive_pattern_semantic " + v.str() +
                                          ": expected WALK, TRAIL or ACYCLIC.");
                }
                return Value(t);
            }
            if (def.name == "query_priority") {
                auto t = upper(v.str());
                if (t != "LOW" && t != "NORMAL" && t != "HIGH") {
                    throw BinderException("Invalid query_priority " + v.str() + ": expected LOW, NORMAL or HIGH.");
                }
                return Value(t);
            }
            if (def.name == "device_placement") {
                auto t = upper(v.str());
                if (t == "CPU") {
                    throw BinderException("device_placement = CPU is not available: this engine "
                                          "has no CPU execution path.");
                }
                if (t != "AUTO" && t != "GPU") {
                    throw BinderException("Invalid device_placement " + v.str() +
                                          ": expected AUTO or GPU.");
                }
                return Value(t);
            }
            return v;
        }
        return Value(v.toString());
    default: break;
    }
    throw BinderException("Setting " + def.name + " expects a value of type " + def.type.toString() +
                          ", not " + v.type().toString() + ".");
}

void Settings::set(const std::string& name, const Value& value) {
    const auto* def = findSetting(name);
    if (!def) {
        throw BinderException("Invalid option name: " + name + ".");
    }
    auto converted = convert(*def, value);
    if (database_ && isDatabaseSetting(def->name)) {
        std::lock_guard lock(database_->mutex_);
        database_->values_[def->name] = std::move(converted);
        database_->version_++;
        return;
    }
    values_[def->name] = std::move(converted);
    version_++;
}

Value Settings::get(const std::string& name) const {
    const auto* def = findSetting(name);
    if (!def) {
        throw BinderException("Invalid option name: " + name + ".");
    }
    if (database_ && isDatabaseSetting(def->name)) {
        std::lock_guard lock(database_->mutex_);
        return database_->values_.at(def->name);
    }
    return values_.at(def->name);
}

std::string Settings::toString(const std::string& name) const {
    return get(name).toString();
}

} // namespace creekdb::main
