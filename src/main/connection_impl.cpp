#include "main/connection_impl.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <thread>

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/error.hpp>

#include "binder/binder.h"
#include "common/issue_ledger.h"
#include "common/log.h"
#include "common/redact.h"
#include "expression/evaluator.h"
#include "expression/expr.h"
#include "extension/arrow_import.h"
#include "extension/attach.h"
#include "expression/function_registry.h"
#include "expression/udf.h"
#include "creekdb/exception.h"
#include "main/async_runner.h"
#include "main/constraint_check.h"
#include "main/cpu_write.h"
#include "main/export_database.h"
#include "main/host_threads.h"
#include "main/query_log.h"
#include "main/restricted.h"
#include "parser/lexer.h"
#include "parser/parser.h"
#include "planner/planner.h"
#include "planner/statement_plan.h"
#include "processor/spill.h"
#include "processor/admission.h"
#include "processor/chunk_util.h"
#include "processor/expr_adapter.h"
#include "processor/operator/file_scan.h"
#include "processor/result_collector.h"
#include "processor/storage_reader.h"
#include "processor/table_function.h"
#include "storage/buffer_manager.h"
#include "storage/file_reader.h"
#include "storage/file_writer.h"
#include "storage/temporal_timezone.h"
#include "storage/memory_governor.h"
#include "storage/transaction.h"

namespace creekdb {

namespace main {

namespace {

using Clock = std::chrono::steady_clock;

// Whether a statement failed for lack of device memory, so that running it again alone can help (GM-12). Our own
// allocations fail with std::bad_alloc (rmm::out_of_memory, gpu::OutOfMemoryError). An allocation that fails inside a
// thrust algorithm of libcudf arrives as a CUDA error instead (audit m-1: "CUDA error encountered at:
// .../cudf/detail/algorithms/reduce.cuh:55: 2 cudaErrorMemoryAllocation", a cudf::cuda_error or a thrust::system_error).
// A quota error is neither: QuotaExceededError is not retried.
bool isOutOfDeviceMemory(const std::exception& e) {
    if (dynamic_cast<const std::bad_alloc*>(&e) != nullptr) {
        return true;
    }
    if (const auto* cuda = dynamic_cast<const cudf::cuda_error*>(&e)) {
        return cuda->error_code() == cudaErrorMemoryAllocation;
    }
    return std::string(e.what()).find("cudaErrorMemoryAllocation") != std::string::npos;
}

// gpu_devices: comma-separated device numbers; anything else gives -1 for that entry.
std::vector<int> parseDevices(const std::string& text) {
    std::vector<int> devices;
    size_t begin = 0;
    while (begin <= text.size() && !text.empty()) {
        const auto end = std::min(text.find(',', begin), text.size());
        const auto item = text.substr(begin, end - begin);
        const bool digits = !item.empty() && std::all_of(item.begin(), item.end(), [](unsigned char c) { return std::isdigit(c); });
        devices.push_back(digits && item.size() < 6 ? std::stoi(item) : -1);
        begin = end + 1;
    }
    return devices;
}

// NEXTVAL / CURRVAL over the statement's transaction.
class TransactionSequences final : public SequenceSource {
public:
    explicit TransactionSequences(storage::Transaction& txn) : txn_(txn) {}
    SequenceRange reserve(const std::string& name, int64_t count) override {
        const auto* def = txn_.catalog().findSequence(name);
        if (!def) {
            throw CatalogException("Sequence " + name + " does not exist.");
        }
        auto values = txn_.nextValues(def->id, static_cast<uint64_t>(std::max<int64_t>(count, 1)));
        auto first = processor::copyInt64ToHost(cudf::slice(values->view(), {0, 1})[0]);
        return SequenceRange{first.at(0), def->increment, def->minValue, def->maxValue, def->cycle};
    }
    int64_t current(const std::string& name) override {
        const auto* def = txn_.catalog().findSequence(name);
        if (!def) {
            throw CatalogException("Sequence " + name + " does not exist.");
        }
        return txn_.currentValue(def->id);
    }

private:
    storage::Transaction& txn_;
};

std::vector<std::string> tableNamesOf(const catalog::Catalog& c) {
    std::vector<std::string> names;
    for (const auto* t : c.tables()) {
        auto put = [&](catalog::table_id_t id) {
            if (names.size() <= id) {
                names.resize(id + 1);
            }
            names[id] = t->name;
        };
        if (t->isNode()) {
            put(t->id);
        } else {
            for (const auto& conn : t->connections) {
                put(conn.id);
            }
        }
    }
    return names;
}

double msSince(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

std::unique_ptr<QueryResultImpl> messageResult(const std::string& message) {
    processor::Schema s;
    s.add(binder::MESSAGE_COLUMN, TypeID::STRING);
    return QueryResultImpl::fromChunk(processor::chunkFromRows(s, {{Value(message)}}));
}

std::unique_ptr<QueryResultImpl> emptyResult() {
    auto r = std::make_unique<QueryResultImpl>();
    return r;
}

// Whether the text calls a function of these names (lower case). Only a call counts: a string, a comment
// or a property that happens to read the same does not.
bool callsAny(const std::string& text, const std::vector<std::string>& names) {
    const auto tokens = parser::tokenize(text);
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
        if (tokens[i].type == parser::TokenType::WORD && tokens[i + 1].type == parser::TokenType::LPAREN &&
            std::find(names.begin(), names.end(), lower(tokens[i].text)) != names.end()) {
            return true;
        }
    }
    return false;
}

// Whether the statement calls a macro that reaches nextval: its text does not say so, and only a
// write transaction logs what a sequence hands out.
bool callsSequenceMacro(const parser::Statement& s, const catalog::Catalog& catalog) {
    auto macros = catalog.macros();
    if (macros.empty()) {
        return false;
    }
    std::vector<std::string> names{"nextval"}; // what makes a macro draw from a sequence
    for (bool grew = true; grew;) {
        grew = false;
        for (auto m : macros) {
            auto name = lower(m->name);
            if (std::find(names.begin(), names.end(), name) != names.end()) {
                continue;
            }
            auto text = m->body;
            for (const auto& [parameter, expression] : m->defaultParameters) {
                text += " " + expression;
            }
            if (callsAny(text, names)) {
                names.push_back(name);
                grew = true;
            }
        }
    }
    names.erase(names.begin());
    return !names.empty() && callsAny(s.text, names);
}

// Whether a statement writes (decides the kind of transaction it runs in).
bool writes(const parser::Statement& s) {
    using K = parser::StatementKind;
    switch (s.kind) {
    case K::QUERY: {
        // NEXTVAL advances a sequence: the statement writes.
        if (lower(s.text).find("nextval") != std::string::npos && callsAny(s.text, {"nextval"})) {
            return true;
        }
        for (const auto& part : s.as<parser::QueryStatement>().parts) {
            for (const auto& c : part.clauses) {
                if (c->isUpdating()) {
                    return true;
                }
                if (c->kind == parser::ClauseKind::CALL_SUBQUERY && writes(*c->as<parser::SubqueryCallClause>().body)) {
                    return true;
                }
                // Table functions that change the database (CREATE_FTS_INDEX ...).
                if (c->kind == parser::ClauseKind::CALL) {
                    const auto& call = c->as<parser::CallClause>();
                    const auto* f = call.function ? processor::findTableFunction(call.function->name)
                                                  : nullptr;
                    if (f && f->writes) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
    case K::EXPLAIN: {
        const auto& e = s.as<parser::ExplainStatement>();
        return e.explain == parser::ExplainKind::PROFILE && writes(*e.statement);
    }
    case K::SET_CONFIG:
        // CALL history_retention = ... changes the catalog (TD-09): it writes, in the statement's transaction.
        return lower(s.as<parser::SetConfigStatement>().option) == "history_retention";
    case K::CREATE_NODE_TABLE:
    case K::CREATE_REL_TABLE:
    case K::CREATE_SEQUENCE:
    case K::CREATE_TYPE:
    case K::CREATE_MACRO:
    case K::DROP:
    case K::ALTER_TABLE:
    case K::COMMENT_ON:
    case K::CREATE_INDEX:
    case K::IMPORT_DATABASE:
    case K::COPY_FROM: return true;
    default: return false;
    }
}

LogicalType valueType(const Value& v) {
    return v.type();
}

// The common type of each parameter's values across a batch's sets (all NULL: missing).
std::map<std::string, LogicalType> batchParameterTypes(const std::vector<Parameters>& sets) {
    std::map<std::string, LogicalType> types;
    for (const auto& set : sets) {
        for (const auto& [name, v] : set) {
            if (v.isNull()) {
                continue;
            }
            auto it = types.find(name);
            if (it == types.end()) {
                types.emplace(name, valueType(v));
            } else {
                it->second = commonType(it->second, valueType(v));
            }
        }
    }
    return types;
}

// CY-91.
bool hasCallInTransactions(const parser::Statement& s) {
    if (s.kind != parser::StatementKind::QUERY) {
        return false;
    }
    for (const auto& part : s.as<parser::QueryStatement>().parts) {
        for (const auto& c : part.clauses) {
            if (c->kind == parser::ClauseKind::CALL_SUBQUERY && c->as<parser::SubqueryCallClause>().inTransactions) {
                return true;
            }
        }
    }
    return false;
}

// LOAD FROM names resolve on this connection (client tables, the USE default).
bool readsLoadFrom(const parser::Statement& s) {
    if (s.kind == parser::StatementKind::EXPLAIN) {
        return readsLoadFrom(*s.as<parser::ExplainStatement>().statement);
    }
    if (s.kind != parser::StatementKind::QUERY) {
        return false;
    }
    for (const auto& part : s.as<parser::QueryStatement>().parts) {
        for (const auto& c : part.clauses) {
            if (c->kind == parser::ClauseKind::LOAD_FROM) {
                return true;
            }
        }
    }
    return false;
}

void collectProfile(const processor::PhysicalOperator& op, int depth, std::vector<OperatorProfile>& out) {
    OperatorProfile p;
    p.id = op.id();
    p.depth = depth;
    p.name = op.name();
    p.details = op.details();
    p.device = op.device();
    p.estimatedRows = op.estimatedRows();
    p.rows = op.stats().rowsOut;
    p.chunks = op.stats().chunksOut;
    p.inclusiveMs = op.stats().inclusiveMs;
    double childMs = 0;
    for (size_t i = 0; i < op.numChildren(); i++) {
        childMs += op.child(i).stats().inclusiveMs;
    }
    p.selfMs = p.inclusiveMs - childMs;
    p.memoryAfter = op.stats().memoryAfter;
    p.memoryPeak = op.stats().memoryPeak;
    uint64_t childTransfer = 0;
    for (size_t i = 0; i < op.numChildren(); i++) {
        p.rowsIn += op.child(i).stats().rowsOut;
        childTransfer += op.child(i).stats().bytesMoved;
    }
    p.transferBytes = op.stats().bytesMoved - std::min(childTransfer, op.stats().bytesMoved);
    p.estimatedBytes = op.estimate().bytes;
    p.estimatedKernels = op.estimate().kernels;
    p.estimatedTransferBytes = op.estimate().transferBytes;
    p.estimatedMs = op.estimate().ms;
    p.deviceMs = op.stats().deviceMs;
    p.bytesMoved = op.stats().bytesMoved;
    p.pipeline = op.pipeline();
    out.push_back(std::move(p));
    if (const auto* sub = op.printedSubplan()) {
        collectProfile(*sub, depth + 1, out);
    }
    for (size_t i = 0; i < op.numChildren(); i++) {
        collectProfile(op.child(i), depth + 1, out);
    }
}

} // namespace

namespace {
// Values in a nested value, counting stops at `limit`.
size_t nestedSize(const Value& v, size_t limit) {
    size_t n = 1;
    for (const auto& c : v.children()) {
        if (n >= limit) break;
        n += nestedSize(c, limit - n);
    }
    return n;
}
} // namespace

// KERN-E7: the query log and the ledger keep a parameter's text only when it is small; a list of 4096 query
// vectors (1.5 million numbers) became text twice per statement, longer than the search itself.
std::string parametersText(const Parameters& parameters) {
    constexpr size_t MAX_VALUES = 64;
    std::map<std::string, std::string> sorted;
    for (const auto& [k, v] : parameters) {
        if (v.isNull()) {
            sorted[k] = "NULL";
        } else if (!v.children().empty() && nestedSize(v, MAX_VALUES + 1) > MAX_VALUES) {
            sorted[k] = v.type().toString() + " of " + std::to_string(v.children().size()) + " elements";
        } else {
            sorted[k] = v.toString();
        }
    }
    std::string s;
    for (const auto& [k, v] : sorted) {
        s += (s.empty() ? "" : ", ") + k + "=" + v;
    }
    return s;
}

ConnectionImpl::ConnectionImpl(DatabaseImpl& database, std::shared_ptr<processor::InterruptState> interrupt)
    : db_(database), settings_(database.settings()),
      interrupt_(interrupt ? std::move(interrupt) : std::make_shared<processor::InterruptState>()),
      queryLog_(database.moduleState().get<QueryLog>("query_log")),
      planCache_(database.moduleState().get<PlanCache>("plan_cache")) {
    const auto& config = db_.config();
    settings_.set("gpu_devices", Value(std::to_string(config.gpuDevice)));
    use_.registry = database.moduleState().get<extension::AttachRegistry>("attach_registry"); // F-4
}

ConnectionImpl::~ConnectionImpl() {
    if (explicit_ && explicit_->isActive()) {
        try {
            db_.storage().rollback(*explicit_);
        } catch (...) {
        }
    }
}

void ConnectionImpl::setRestricted() {
    if (explicit_) {
        throw TransactionException("Restricted mode cannot be entered inside an explicit transaction: commit "
                                   "or roll it back first.");
    }
    restricted_ = true;
}

void ConnectionImpl::setTimeout(uint64_t timeoutMs) {
    settings_.set("timeout", Value(static_cast<int64_t>(timeoutMs)));
}

void ConnectionImpl::interrupt() {
    interrupt_->requests.fetch_add(1);
    interrupt_->interrupted = true;
}

void ConnectionImpl::beginCall() {
    interruptSeen_ = interruptBaseline_ ? *interruptBaseline_ : interrupt_->requests.load();
    interruptBaseline_.reset();
    extension::resetRevokedUse(use_); // F-4: the last call reported that another connection detached it
}

// AP-17: what a statement reports to Connection::setProgressHandler. The operators of a plan may run
// on several threads, so everything happens under the lock.
class ConnectionImpl::ProgressTracker {
public:
    ProgressTracker(std::function<bool(const QueryProgress&)> handler, std::shared_ptr<processor::InterruptState> state)
        : handler_(std::move(handler)), state_(std::move(state)), start_(Clock::now()), lastCall_(start_) {}

    void setOperators(uint64_t total) {
        std::lock_guard lock(mutex_);
        progress_.operatorsTotal = total;
    }
    void operatorFinished() {
        std::lock_guard lock(mutex_);
        progress_.operatorsFinished = std::min(progress_.operatorsFinished + 1, progress_.operatorsTotal);
        call();
    }
    void rows(uint64_t count) {
        std::lock_guard lock(mutex_);
        progress_.rowsProduced += count;
        callIfDue();
    }
    void poll() {
        std::lock_guard lock(mutex_);
        callIfDue();
    }
    // A-19: the connection's handler was removed or replaced, possibly from inside the handler (so
    // no lock here): the running statement makes no more calls with the old one.
    void detach() { detached_.store(true); }
    // The plan is done; canceling now changes nothing.
    void finished() {
        std::lock_guard lock(mutex_);
        progress_.operatorsFinished = progress_.operatorsTotal;
        call();
    }

private:
    void callIfDue() {
        if (Clock::now() - lastCall_ >= std::chrono::milliseconds(50)) {
            call();
        }
    }
    void call() {
        if (canceled_ || detached_.load()) {
            return; // the operators on their way to the next check do not report any more
        }
        lastCall_ = Clock::now();
        progress_.elapsedMs = std::chrono::duration<double, std::milli>(lastCall_ - start_).count();
        bool goOn = false;
        try {
            goOn = handler_(progress_);
        } catch (const std::exception& e) {
            CREEKDB_LOG(Warn, "client", std::string("A progress handler threw, the statement is canceled: ") + e.what());
        } catch (...) {
            CREEKDB_LOG(Warn, "client", "A progress handler threw, the statement is canceled.");
        }
        if (!goOn) {
            canceled_ = true;
            state_->requests.fetch_add(1);
            state_->interrupted = true;
        }
    }

    std::mutex mutex_;
    std::function<bool(const QueryProgress&)> handler_;
    std::shared_ptr<processor::InterruptState> state_;
    Clock::time_point start_, lastCall_;
    QueryProgress progress_;
    bool canceled_ = false;
    std::atomic<bool> detached_{false};
};

void ConnectionImpl::setProgressHandler(std::function<bool(const QueryProgress&)> handler) {
    if (activeProgress_) {
        activeProgress_->detach();
    }
    progressHandler_ = std::move(handler);
}

void ConnectionImpl::applySetting(const std::string& name, const Value& value) {
    auto n = lower(name);
    // G-3: a pooled connection goes back "in the state of a new one", which a change to the database or the
    // process cannot be: the lease does not make it.
    if (pooled_ && isDatabaseSetting(n)) {
        throw BinderException("Setting " + n + " belongs to the database, not to the session: a connection of a "
                              "ConnectionPool cannot change it. Set it on a connection of the program's own.");
    }
    // Checked before the setting changes.
    if (n == "threads" && value.type().isInteger() && value.get<int64_t>() >= 0 &&
        static_cast<uint64_t>(value.get<int64_t>()) > db_.config().maxNumThreads) {
        throw BinderException("threads cannot exceed the database's maxNumThreads (" +
                              std::to_string(db_.config().maxNumThreads) + ").");
    }
    if (n == "gpu_devices") {
        const auto requested = value.isNull() ? std::string() : value.toString();
        if (requested.empty()) {
            throw BinderException("gpu_devices cannot be empty: this engine has no CPU execution "
                                  "path.");
        }
        // EE-24: a comma-separated list; the database's own device must come first, since storage
        // lives there. A device may repeat: several logical devices on one card.
        const auto devices = parseDevices(requested);
        if (devices.empty() || devices[0] != db_.config().gpuDevice) {
            throw BinderException("This database runs on GPU " +
                                  std::to_string(db_.config().gpuDevice) +
                                  " (SystemConfig::gpuDevice): gpu_devices must start with it.");
        }
        for (auto d : devices) {
            if (d < 0 || d >= gpu::deviceCount()) {
                throw BinderException("There is no GPU " + std::to_string(d) + ".");
            }
        }
    }
    LogLevel logLevel = LogLevel::Warn;
    if (n == "log_level" && (value.isNull() || !parseLogLevel(value.toString(), logLevel))) {
        throw BinderException("log_level must be one of trace, debug, info, warn, error, off.");
    }
    const Value previous = settings_.get(n);
    settings_.set(n, value);
    // OPS-06: a statement with a quota past the device limit could never start, a CALL to undo it included.
    if (n == "query_memory_quota" && static_cast<uint64_t>(settings_.getInt(n)) > gpu::memoryLimit()) {
        settings_.set(n, previous);
        throw BinderException("query_memory_quota cannot exceed the device memory limit (" +
                              std::to_string(gpu::memoryLimit()) + " bytes).");
    }
    auto& storage = db_.storage();
    if (n == "log_level") {
        setLogLevel(logLevel);
    } else if (n == "threads") {
        setHostThreads(static_cast<uint64_t>(settings_.getInt(n)));
    } else if (n == "gpu_max_concurrent_queries") {
        // G-17: the process's limit changes when someone sets it, not with every statement of every session.
        processor::QueryAdmission::instance().setMaxConcurrent(static_cast<int>(std::min<int64_t>(settings_.getInt(n), INT32_MAX)));
    } else if (n == "gpu_memory_limit") {
        auto limit = settings_.getInt(n);
        storage.setDeviceCacheLimit(limit > 0 ? static_cast<uint64_t>(limit) : gpu::memoryLimit() / 2);
    } else if (n == "spill_to_disk") {
        storage.bufferManager().setSpillToDisk(settings_.getBool(n));
    } else if (n == "spill_max_bytes") {
        storage.bufferManager().setSpillLimit(static_cast<uint64_t>(std::max<int64_t>(settings_.getInt(n), 0)));
    } else if (n == "delta_merge_interval_ms") {
        storage.setDeltaMergeInterval(static_cast<uint32_t>(std::min<int64_t>(settings_.getInt(n), INT32_MAX)));
    } else if (n == "delta_max_unmerged_rows" && storage.delta()) {
        storage.delta()->setMaxUnmergedRows(static_cast<uint64_t>(std::max<int64_t>(settings_.getInt(n), 1)));
    } else if (n == "idle_in_transaction_timeout") {
        storage.setIdleTransactionTimeout(std::max<int64_t>(settings_.getInt(n), 0));
    } else if (n == "cpu_write_index_rows" && storage.delta()) {
        storage.delta()->setIndexMaxRows(static_cast<uint64_t>(std::max<int64_t>(settings_.getInt(n), 0)));
    } else if (n == "auto_checkpoint" || n == "checkpoint_threshold" || n == "force_checkpoint_on_close") {
        storage.setCheckpointPolicy(settings_.getBool("auto_checkpoint"),
            static_cast<uint64_t>(settings_.getInt("checkpoint_threshold")),
            settings_.getBool("force_checkpoint_on_close"));
    }
}

binder::BindOptions ConnectionImpl::bindOptions() {
    binder::BindOptions options;
    options.tableFunctions = tableFunctionContext();
    options.maxVarLengthDepth = static_cast<uint64_t>(settings_.getInt("var_length_extend_max_depth"));
    auto semantic = settings_.getString("recursive_pattern_semantic");
    options.defaultSemantic = semantic == "TRAIL"     ? binder::PathSemantic::TRAIL
                              : semantic == "ACYCLIC" ? binder::PathSemantic::ACYCLIC
                                                      : binder::PathSemantic::WALK;
    options.sessionValidTime = settings_.getString("valid_time"); // temporal hook (TQ-01)
    options.homeDirectory = settings_.getString("home_directory");
    options.fileSearchPath = settings_.getString("file_search_path");
    options.clientTables = &clientTables_;
    return options;
}

void ConnectionImpl::registerTable(const std::string& name, Chunk table) {
    clientTables_[lower(name)] = std::make_shared<const Chunk>(std::move(table));
}

void ConnectionImpl::unregisterTable(const std::string& name) {
    if (!clientTables_.erase(lower(name))) {
        throw BinderException("No client table is registered as " + name + ".");
    }
}

int ConnectionImpl::priorityLevel() const {
    const auto name = settings_.getString("query_priority");
    return name == "LOW" ? 0 : name == "HIGH" ? 2 : 1;
}

// OPS-05: statement text, parameter types, and the settings binding and planning read (all but those
// only execution or the session's bookkeeping read).
std::string ConnectionImpl::planCacheKey(const std::string& text, const Parameters& parameters) {
    std::vector<std::string> types;
    types.reserve(parameters.size());
    for (const auto& [name, v] : parameters) {
        types.push_back(name + ':' + (v.isNull() ? std::string("ANY") : v.type().toString()));
    }
    return planCacheKey(text, std::move(types), {});
}

// KERN-O3: a batch's plan, by the types the batch binds with (missing: all NULL) and the class of its size
// (sizes within a factor of about four share a plan: estimates scale with it, results do not).
std::string ConnectionImpl::planCacheKey(const std::string& text, const std::map<std::string, LogicalType>& types,
    size_t sets) {
    std::vector<std::string> named;
    named.reserve(types.size());
    for (const auto& [name, type] : types) {
        named.push_back(name + ':' + type.toString());
    }
    return planCacheKey(text, std::move(named),
        "batched:" + std::to_string((std::bit_width(static_cast<uint64_t>(sets)) + 1) / 2));
}

std::string ConnectionImpl::planCacheKey(const std::string& text, std::vector<std::string> types,
    const std::string& kind) {
    if (fingerprintVersion_ != settings_.version()) {
        static const std::set<std::string> executionOnly = {"timeout", "progress_bar", "log_level", "threads",
            "warning_limit", "query_history_size", "slow_query_threshold_ms", "slow_query_log", "plan_cache_size",
            "query_memory_quota", "query_priority", "gpu_batch_window_ms", "gpu_max_batch", "write_wait_timeout",
            "idle_in_transaction_timeout",
            "gpu_max_concurrent_queries", "checkpoint_threshold", "auto_checkpoint", "force_checkpoint_on_close",
            "spill_to_disk", "spill_max_bytes", "debug_enable_multi_writes"};
        fingerprint_.clear();
        for (const auto& d : settingDefinitions()) {
            if (!executionOnly.count(d.name)) {
                fingerprint_ += d.name + '=' + settings_.toString(d.name) + '\x1f';
            }
        }
        fingerprintVersion_ = settings_.version();
    }
    std::sort(types.begin(), types.end());
    std::string key = text;
    key += '\x1e';
    for (const auto& t : types) {
        key += t + '\x1f';
    }
    key += '\x1e';
    key += kind;
    // The session's USE target (the ATTACH itself, not only its alias), as in the batch key (NEW-2).
    key += std::string("\x1euse=", 5) + use_.alias + '\x1f' + std::to_string(use_.generation) +
           (use_.revoked ? "\x1frevoked" : "");
    // Binding can depend on the restriction (a T_* call refuses seeds from a file there): a restricted
    // connection never runs a plan an unrestricted one of the same database bound.
    if (restricted_) {
        key += std::string("\x1erestricted", 11);
    }
    key += '\x1e';
    key += fingerprint_;
    return key;
}

processor::TableFunctionContext ConnectionImpl::tableFunctionContext() {
    processor::TableFunctionContext ctx;
    ctx.setting = [this](const std::string& name) {
        // Belongs to the process: another connection or setLogLevel may have changed it.
        const auto n = lower(name);
        if (n == "log_level") {
            return std::string(logLevelName(getLogLevel()));
        }
        if (n == "gpu_max_concurrent_queries") {
            return std::to_string(processor::QueryAdmission::instance().maxConcurrent());
        }
        return settings_.toString(name);
    };
    ctx.graphs = &graphs_;
    ctx.warnings = &warnings_;
    ctx.database = &db_.moduleState();
    ctx.restricted = restricted_;
    return ctx;
}

std::unique_ptr<QueryResult> ConnectionImpl::query(std::string_view text) {
    beginCall();
    auto start = Clock::now();
    std::vector<std::unique_ptr<parser::Statement>> statements;
    try {
        statements = parser::parse(text);
    } catch (const Exception& e) {
        return std::make_unique<QueryResult>(QueryResultImpl::failure(e.what()));
    }
    if (statements.empty()) {
        return std::make_unique<QueryResult>(QueryResultImpl::failure("Connection Exception: Query is empty."));
    }
    double parseMs = msSince(start);
    std::vector<std::unique_ptr<QueryResultImpl>> results;
    for (const auto& s : statements) {
        auto r = run(*s, {}, nullptr);
        r->parseMs = parseMs / static_cast<double>(statements.size());
        r->compileMs += r->parseMs;
        bool failed = !r->success;
        results.push_back(std::move(r));
        if (failed) {
            break;
        }
    }
    std::unique_ptr<QueryResult> next;
    for (auto it = results.rbegin(); it != results.rend(); ++it) {
        (*it)->next = std::move(next);
        next = std::make_unique<QueryResult>(std::move(*it));
    }
    return next;
}

std::unique_ptr<PreparedStatement> ConnectionImpl::prepare(std::string_view text) {
    FunctionScope functions(&db_); // expression hook: FN-UDF
    extension::UseScope useScope(&use_);
    auto impl = std::make_unique<PreparedStatementImpl>();
    impl->text = std::string(text);
    try {
        auto statements = parser::parse(text);
        if (statements.size() != 1) {
            throw BinderException("A prepared statement must hold exactly one statement.");
        }
        impl->statement = std::shared_ptr<parser::Statement>(std::move(statements[0]));
        auto options = bindOptions();
        options.preparing = true;
        auto txn = db_.storage().beginReadOnly();
        if (restricted_) {
            checkRestrictedStatement(*impl->statement, txn->catalog()); // before binding: it can reach out
        }
        binder::Binder binder(txn->catalog(), options);
        impl->bound = binder.bind(*impl->statement);
        if (restricted_ && !restrictedBoundAllowed(*impl->bound)) {
            throw BinderException("Restricted connection: the statement is not a read-only query.");
        }
        db_.storage().commit(*txn);
    } catch (const std::exception& e) {
        impl->success = false;
        impl->errorMessage = e.what();
    }
    return std::make_unique<PreparedStatement>(std::move(impl));
}

std::unique_ptr<QueryResult> ConnectionImpl::execute(PreparedStatement& statement,
    const Parameters& parameters) {
    beginCall();
    auto& impl = statement.impl();
    if (!impl.success) {
        return std::make_unique<QueryResult>(QueryResultImpl::failure(impl.errorMessage));
    }
    // PL-50: concurrent executions of a read-only query within the window run as one batch.
    auto window = settings_.getInt("gpu_batch_window_ms");
    if (window > 0 && !explicit_ && clientTables_.empty() && impl.bound->readOnly &&
        impl.bound->type == binder::StatementType::QUERY) {
        // A batch runs with the settings of the connection that leads it: only executions with the
        // same settings can share one (valid_time, timezone and the like change the answer).
        std::string key = impl.text;
        for (const auto& d : settingDefinitions()) {
            if (d.name != "gpu_batch_window_ms" && d.name != "gpu_max_batch") {
                key += '\0' + d.name + '=' + settings_.toString(d.name);
            }
        }
        // Security review G-22: one connection's statement answers for another's only when text, settings
        // and what the text's names mean are the same. Projected graphs are per connection (a table
        // function's first argument may name one), so their definitions are part of the key.
        for (const auto& g : graphs_.all()) {
            key += '\0' + g.name + '\1' + g.direction + '\1' + g.cypher;
            for (auto t : g.nodeTables) key += '\1' + std::to_string(t);
            key += '\2';
            for (auto t : g.relTables) key += '\1' + std::to_string(t);
            for (const auto& [t, predicate] : g.predicates) key += '\2' + std::to_string(t) + '=' + predicate;
        }
        // The leader's USE answers for the waiters (NEW-2): only executions with the same USE target (the
        // same ATTACH, not only the same alias) share a batch.
        key += std::string("\0use=", 5) + use_.alias + '\1' + std::to_string(use_.generation) +
               (use_.revoked ? "\1revoked" : "");
        // A restricted connection's execution is never answered by an unrestricted leader's, nor the
        // other way round (the leader's checks are the ones that run).
        key += restricted_ ? std::string("\0restricted", 11) : std::string("\0unrestricted", 13);
        // ... and each waiter keeps its own interrupt and timeout.
        BatchScheduler::Cancel cancel;
        cancel.interrupted = [state = interrupt_, seen = interruptSeen_] { return state->requests.load() != seen; };
        if (const auto timeout = settings_.getInt("timeout"); timeout > 0) {
            cancel.deadline = Clock::now() + std::chrono::milliseconds(timeout);
        }
        cancel.alone = [&](const Parameters& own) {
            // The request's deadline counts from its execute() call, the wait in the window included.
            batchDeadline_ = cancel.deadline;
            struct Reset {
                ConnectionImpl& c;
                ~Reset() { c.batchDeadline_.reset(); }
            } reset{*this};
            return run(*impl.statement, own, nullptr);
        };
        auto result = db_.batchScheduler().submit(key, parameters,
            std::chrono::milliseconds(window), static_cast<size_t>(settings_.getInt("gpu_max_batch")),
            [&](const std::vector<Parameters>& sets) {
                return runIsolated(*impl.statement, *impl.bound, sets, cancel.deadline);
            },
            cancel);
        return std::make_unique<QueryResult>(std::move(result));
    }
    return std::make_unique<QueryResult>(run(*impl.statement, parameters, nullptr));
}

std::unique_ptr<QueryResult> ConnectionImpl::executeBatch(PreparedStatement& statement,
    const std::vector<Parameters>& parameterSets) {
    beginCall();
    auto& impl = statement.impl();
    if (!impl.success) {
        return std::make_unique<QueryResult>(QueryResultImpl::failure(impl.errorMessage));
    }
    if (!impl.bound->readOnly || impl.bound->type != binder::StatementType::QUERY) {
        return std::make_unique<QueryResult>(QueryResultImpl::failure(
            "Binder error: executeBatch runs read-only queries only."));
    }
    if (parameterSets.empty()) {
        return std::make_unique<QueryResult>(
            QueryResultImpl::failure("Binder error: executeBatch needs at least one parameter set."));
    }
    std::optional<Clock::time_point> deadline;
    if (const auto timeoutMs = settings_.getInt("timeout"); timeoutMs > 0) {
        deadline = Clock::now() + std::chrono::milliseconds(timeoutMs);
    }
    return std::make_unique<QueryResult>(runIsolated(*impl.statement, *impl.bound, parameterSets, deadline));
}

// A batch whose execution fails (e.g. one parameter set divides by zero) is re-run set by set:
// the result has the rows of every set that succeeds alone and the error of every set that
// fails (QueryResultImpl::batchErrors), so one bad parameter set does not fail the others.
std::unique_ptr<QueryResultImpl> ConnectionImpl::runIsolated(const parser::Statement& statement,
    const binder::BoundStatement& bound, const std::vector<Parameters>& sets,
    std::optional<Clock::time_point> deadline) {
    // PL-52: a batch reads one snapshot, also when its sets run one by one after a failure.
    std::unique_ptr<storage::Transaction> own;
    if (!explicit_ && !bound.asOfSystemTime && !writes(statement) &&
        !(statement.kind == parser::StatementKind::QUERY && callsSequenceMacro(statement, *db_.storage().catalog()))) {
        own = db_.storage().beginReadOnly();
    }
    struct Finish {
        DatabaseImpl& db;
        std::unique_ptr<storage::Transaction>& txn;
        ~Finish() {
            if (txn && txn->isActive()) {
                db.storage().commit(*txn);
            }
        }
    } finish{db_, own};
    // KERN-O8 / E8: one deadline for the batch and its set-by-set fallback (each set used to get the whole
    // timeout again: up to N times it).
    struct BatchDeadline {
        ConnectionImpl& c;
        ~BatchDeadline() { c.batchDeadline_.reset(); }
    } batchDeadline{*this};
    batchDeadline_ = deadline;
    // KERN-O7: a statement whose batch could not be bound or planned (a parameter where a batched plan cannot
    // take one: a recursive pattern's predicate...) runs set by set at once, until the catalog changes.
    // Versioned like a cached plan: the catalog the batch reads (its snapshot's) and the user functions. Not
    // under USE: the attached database's catalog is not versioned here.
    std::string unbatchableKey;
    std::optional<std::string> unbatchable;
    const storage::Transaction* reads = own ? own.get() : explicit_.get();
    const std::pair<uint64_t, uint64_t> version{
        reads ? reads->catalog().version() : db_.storage().catalog()->version(),
        FunctionRegistry::instance().userFunctionGeneration()};
    if (use_.alias.empty()) {
        try {
            std::vector<std::string> types;
            for (const auto& [name, type] : batchParameterTypes(sets)) {
                types.push_back(name + ':' + type.toString());
            }
            unbatchableKey = planCacheKey(statement.text, std::move(types), "unbatchable");
            unbatchable = planCache_->unbatchable(unbatchableKey, version);
        } catch (const std::exception&) {
            unbatchableKey.clear(); // e.g. parameter types without a common type: the batch reports it
        }
    }
    if (!unbatchable) {
        auto batch = run(statement, {}, &sets, own.get());
        if (batch->success) {
            return batch;
        }
        // A batch stopped by interrupt() or the timeout is not run again set by set: the call fails.
        if (lastStopped_) {
            batch->stopped = true;
            return batch;
        }
        if (lastUncompiled_ && !unbatchableKey.empty()) {
            planCache_->markUnbatchable(unbatchableKey, version, batch->errorMessage);
        }
    }
    // Also for one set: a plan that cannot run as a batch (a table function whose arguments are
    // parameters is bound again with their values) must still answer for it.
    std::vector<std::unique_ptr<QueryResultImpl>> singles(sets.size());
    std::vector<std::string> names;
    std::vector<LogicalType> types;
    std::map<int64_t, std::string> errors;
    size_t rerun = 0;
    for (size_t i = 0; i < sets.size(); i++) {
        auto r = run(statement, sets[i], nullptr, own.get());
        rerun++;
        if (!r->success && lastStopped_) {
            // The shared deadline passed or the call was interrupted: the sets left would stop too.
            r->batchSetsRerun = rerun;
            r->stopped = true;
            return r;
        }
        if (!r->success) {
            errors[static_cast<int64_t>(i)] = r->errorMessage;
            continue;
        }
        if (names.empty()) {
            names = r->names;
            types = r->types;
        }
        singles[i] = std::move(r);
    }
    if (names.empty()) {
        // Every set failed: the batch fails with the first error.
        auto r = QueryResultImpl::failure(errors.begin()->second);
        r->batchErrors = std::move(errors);
        r->batchSetsRerun = rerun;
        return r;
    }
    std::vector<std::unique_ptr<cudf::table>> parts;
    std::vector<cudf::table_view> views;
    for (size_t i = 0; i < sets.size(); i++) {
        if (!singles[i]) {
            continue;
        }
        auto device = singles[i]->releaseDevice();
        auto n = device->num_rows();
        auto columns = device->release();
        columns.insert(columns.begin(), processor::constantColumn(Value(static_cast<int64_t>(i)), n));
        parts.push_back(std::make_unique<cudf::table>(std::move(columns)));
        views.push_back(parts.back()->view());
    }
    Chunk chunk;
    chunk.table = cudf::concatenate(views, gpu::stream());
    chunk.names.push_back("q");
    chunk.types.push_back(TypeID::INT64);
    chunk.names.insert(chunk.names.end(), names.begin(), names.end());
    chunk.types.insert(chunk.types.end(), types.begin(), types.end());
    auto r = QueryResultImpl::fromChunk(std::move(chunk));
    r->batchErrors = std::move(errors);
    r->batchSetsRerun = rerun;
    return r;
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::run(const parser::Statement& statement,
    const Parameters& parameters, const std::vector<Parameters>* batch, storage::Transaction* snapshot) {
    const auto historySize = settings_.getInt("query_history_size");
    const auto threshold = settings_.getInt("slow_query_threshold_ms");
    if (historySize <= 0 && threshold < 0) {
        return runGoverned(statement, parameters, batch, snapshot);
    }
    // OPS-04: the statement goes into the database's history, and into the slow-query log when slow.
    const auto start = Clock::now();
    auto startText = utcNowMs();
    auto result = runGoverned(statement, parameters, batch, snapshot);
    const double ms = msSince(start);
    QueryRecord r;
    r.start = std::move(startText);
    r.query = statement.text;
    r.parameters = batch ? std::to_string(batch->size()) + " parameter sets" : parametersText(parameters);
    r.totalMs = ms;
    r.compileMs = result->compileMs;
    r.executionMs = result->executionMs;
    r.rows = result->success ? result->numRows() : 0;
    r.success = result->success;
    r.error = result->success ? std::string() : result->errorMessage;
    r.slow = threshold >= 0 && ms >= static_cast<double>(threshold);
    if (r.slow) {
        CREEKDB_LOG(Info, "query",
            "slow statement, " + std::to_string(ms) + " ms: " + redactSecrets(statement.text).substr(0, 200));
    }
    queryLog_->add(std::move(r), static_cast<size_t>(std::max<int64_t>(historySize, 0)),
        settings_.getString("slow_query_log"), db_.inMemory() ? std::string(":memory:") : db_.path());
    return result;
}

// KERN-B8: how long a write outside an explicit transaction (and BEGIN) waits for the writer, and retries
// after write conflicts.
std::chrono::milliseconds ConnectionImpl::writeWait() const {
    // Clamped to a day: Clock::now() + an INT64_MAX of milliseconds would overflow.
    return std::chrono::milliseconds(std::clamp<int64_t>(settings_.getInt("write_wait_timeout"), 0, 86400000));
}

namespace {

constexpr int MAX_CONFLICT_RETRIES = 20;

// The CPU path's first-committer-wins conflict (delta_store.cpp `conflict`, CW2 / CW10).
bool isWriteConflict(const std::exception& e) {
    if (!dynamic_cast<const TransactionException*>(&e)) {
        return false;
    }
    const std::string what = e.what();
    return what.find("Write conflict on ") != std::string::npos &&
           what.find("Retry the transaction.") != std::string::npos;
}

// interrupt() or the statement's timeout stopped it (KERN-O8: a batch is not re-run set by set then).
bool isStop(const std::exception& e) {
    return dynamic_cast<const InterruptException*>(&e) || dynamic_cast<const TimeoutException*>(&e);
}

// 1, 2, 4 ... 32 ms, jittered, not past `until`; the statement's interrupt and timeout count.
void conflictBackoff(int attempt, Clock::time_point until) {
    thread_local std::minstd_rand random(std::random_device{}());
    const double base = static_cast<double>(1 << std::min(attempt, 5));
    const auto pause = std::chrono::microseconds(static_cast<int64_t>(
        base * 1000.0 * std::uniform_real_distribution<double>(0.5, 1.5)(random)));
    const auto end = std::min(until, Clock::now() + pause);
    while (Clock::now() < end) {
        processor::checkStatement();
        std::this_thread::sleep_for(std::min<Clock::duration>(end - Clock::now(), std::chrono::milliseconds(5)));
    }
}

} // namespace

// storage hook (GM-12): a statement starts when device memory allows; one that runs out of memory
// outside an explicit transaction left nothing behind and runs again, alone.
std::unique_ptr<QueryResultImpl> ConnectionImpl::runGoverned(const parser::Statement& statement,
    const Parameters& parameters, const std::vector<Parameters>* batch, storage::Transaction* snapshot) {
    // Cleared only if no interrupt came since the call began. In this order, an interrupt() that
    // comes in between is not lost: it stores true after this store, or the second line sees it.
    interrupt_->interrupted = false;
    if (interrupt_->requests.load() != interruptSeen_) {
        interrupt_->interrupted = true;
    }
    activeProgress_ = progressHandler_ ? std::make_shared<ProgressTracker>(progressHandler_, interrupt_) : nullptr;
    // OPS-06: one deadline for the whole statement, the time it waits to start included.
    struct Governed {
        ConnectionImpl& c;
        ~Governed() {
            c.governed_ = false;
            c.statementDeadline_.reset();
        }
    } governed{*this};
    const auto timeoutMs = settings_.getInt("timeout");
    statementDeadline_.reset();
    if (timeoutMs > 0) {
        statementDeadline_ = Clock::now() + std::chrono::milliseconds(timeoutMs);
    }
    if (batchDeadline_ && (!statementDeadline_ || *batchDeadline_ < *statementDeadline_)) {
        statementDeadline_ = batchDeadline_; // KERN-O8: a batch's statements share its deadline
    }
    lastStopped_ = false;
    lastUncompiled_ = false;
    governed_ = true;
    // KERN-B8 / G-8: a statement of a watched explicit write transaction keeps it from counting as idle; a
    // transaction rolled back for idle_in_transaction_timeout fails this statement and is gone.
    if (explicit_) {
        try {
            db_.storage().claimIdle(*explicit_);
        } catch (const std::exception& e) {
            explicit_.reset();
            // ROLLBACK asks for what already happened: it succeeds. Anything else, COMMIT included, reports it.
            if (statement.kind == parser::StatementKind::TRANSACTION &&
                statement.as<parser::TransactionStatement>().action == parser::TransactionAction::ROLLBACK) {
                return emptyResult();
            }
            return QueryResultImpl::failure(e.what());
        }
    }
    struct IdleAgain {
        ConnectionImpl& c;
        ~IdleAgain() {
            if (c.explicit_ && c.explicit_->isActive()) {
                try {
                    c.db_.storage().releaseIdle(*c.explicit_);
                } catch (...) {
                }
            }
        }
    } idleAgain{*this};
    // Work that waits outside the engine while the statement is bound (a provider call of a constant
    // CREATE_EMBEDDING) is held to the same interrupt flag and deadline.
    processor::StatementScope statementScope({interrupt_, statementDeadline_});
    // EE-35: on a lost context nothing waits to start (the statements it would wait for may never end).
    if (gpu::contextLost()) {
        return QueryResultImpl::failure(gpu::contextLostReason());
    }
    auto check = [state = interrupt_, deadline = statementDeadline_] {
        if (state->interrupted.load(std::memory_order_relaxed)) {
            throw InterruptException("Query was interrupted.");
        }
        if (deadline && Clock::now() > *deadline) {
            throw TimeoutException("Query exceeded the timeout while waiting to start.");
        }
    };
    if (statement.kind == parser::StatementKind::TRANSACTION) {
        // BEGIN, COMMIT and ROLLBACK do not wait to start. Neither does CHECKPOINT, but one that runs out of memory
        // has left no trace (its files are discarded, nothing is published): like any statement it runs once more,
        // alone and with the cache emptied (audit m-2: one failed allocation used to fail it).
        lastOutOfMemory_ = false;
        auto result = runOnce(statement, parameters, batch, snapshot);
        const bool checkpoint = statement.as<parser::TransactionStatement>().action == parser::TransactionAction::CHECKPOINT;
        if (!result->success && lastOutOfMemory_ && checkpoint) {
            CREEKDB_LOG(Warn, "memory", "A checkpoint ran out of device memory, it runs again alone");
            try {
                auto ticket = storage::MemoryGovernor::instance().admitAlone(check);
                db_.storage().releaseCachedMemory();
                result = runOnce(statement, parameters, batch, snapshot);
            } catch (const std::exception& e) {
                return QueryResultImpl::failure(e.what());
            }
        }
        return result;
    }
    // OPS-06: the statement's device memory quota and its priority among statements waiting to start.
    const auto quota = static_cast<uint64_t>(settings_.getInt("query_memory_quota"));
    const int priority = priorityLevel();
    // GPU-B7: every statement has an account, also without a quota (which tracks nothing per allocation): it says how
    // much a retry after running out of memory needs.
    auto account = std::make_shared<gpu::QueryMemoryAccount>(quota > 0 ? quota : gpu::QueryMemoryAccount::NO_QUOTA);
    auto& governor = storage::MemoryGovernor::instance();
    bool wasExplicit = explicit_ != nullptr;
    try {
        auto ticket = governor.admit(check, quota, priority);
        gpu::QueryMemoryScope counted(account);
        lastOutOfMemory_ = false;
        const auto overflowBefore = gpu::hostOverflow().allocations;
        auto result = runOnce(statement, parameters, batch, snapshot);
        // KERN-B8: an auto-commit write that lost a write conflict (found at commit, before anything was installed
        // or returned) runs again after a backoff: at most MAX_CONFLICT_RETRIES more times, within
        // write_wait_timeout and the statement's timeout. Not inside an explicit transaction, nor a batch. The
        // admission ticket is given back while it sleeps.
        if (!result->success && lastWriteConflict_ && !wasExplicit && !explicit_ && !batch && !snapshot) {
            const auto retryUntil = Clock::now() + writeWait();
            for (int retry = 0; !result->success && lastWriteConflict_ && retry < MAX_CONFLICT_RETRIES &&
                                Clock::now() < retryUntil;
                 retry++) {
                ticket = {};
                conflictBackoff(retry, retryUntil);
                ticket = governor.admit(check, quota, priority);
                result = runOnce(statement, parameters, batch, snapshot);
            }
        }
        const auto overflow = gpu::hostOverflow();
        if (overflow.allocations != overflowBefore) {
            CREEKDB_LOG(Info, "memory", "Device memory ran short: " + std::to_string(overflow.allocations - overflowBefore) +
                                         " allocations went to host memory, which now holds " +
                                         std::to_string(overflow.bytes >> 20) + " MiB: " + redactSecrets(statement.text));
        }
        if (!result->success && lastOutOfMemory_ && !wasExplicit) {
            // GPU-B7: it runs again beside the others with room for what it took plus the allocation that failed,
            // and alone when that is more than half the limit or not known: host memory was used (the device was
            // full, so what it took says little), or it took nothing. A retry beside the others that runs out of
            // memory again runs once more alone, as every retry did before.
            const uint64_t footprint = account->footprint();
            const uint64_t need = overflow.allocations != overflowBefore || footprint == 0 ? 0 : footprint + account->failed();
            CREEKDB_LOG(Warn, "memory", "A statement ran out of device memory (took " + std::to_string(footprint >> 20) +
                                         " MiB), it runs again with the cache emptied: " + redactSecrets(statement.text));
            ticket = {};
            ticket = governor.admitRetry(check, need, quota);
            db_.storage().releaseCachedMemory();
            lastOutOfMemory_ = false;
            result = runOnce(statement, parameters, batch, snapshot);
            if (!result->success && lastOutOfMemory_ && ticket.besideOthers()) {
                CREEKDB_LOG(Warn, "memory", "It ran out of device memory beside other statements, it runs again alone: " +
                                             redactSecrets(statement.text));
                ticket = {};
                ticket = governor.admitAlone(check);
                db_.storage().releaseCachedMemory();
                result = runOnce(statement, parameters, batch, snapshot);
            }
        }
        return result;
    } catch (const std::exception& e) {
        // Admission failed (interrupt, timeout, a quota that can never be had), or a CUDA call around the run did.
        lastStopped_ = isStop(e);
        if (gpu::contextLost()) {
            const auto reason = gpu::contextLostReason();
            const std::string what = e.what();
            return QueryResultImpl::failure(what.find(reason) != std::string::npos ? reason : reason + " " + what);
        }
        return QueryResultImpl::failure(e.what());
    }
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::runOnce(const parser::Statement& statement,
    const Parameters& parameters, const std::vector<Parameters>* batch, storage::Transaction* snapshot) {
    FunctionScope functions(&db_); // expression hook: FN-UDF
    extension::UseScope useScope(&use_); // F-4 / G-2: USE is this session's
    ledger::QueryScope scope(redactSecrets(statement.text),
        batch ? std::to_string(batch->size()) + " parameter sets" : parametersText(parameters),
        db_.path());
    auto start = Clock::now();
    bool keepTransaction = false;
    committedPart_ = false;
    lastWriteConflict_ = false;
    lastUncompiled_ = false;
    compiled_ = false;
    if (gpu::contextLost()) {
        return QueryResultImpl::failure(gpu::contextLostReason());
    }
    CREEKDB_LOG(Debug, "query", "running: " + redactSecrets(statement.text));
    storage::SessionTimeZoneScope zoneScope(sessionZone_.get()); // tstorage hook (TD-10)
    try {
        gpu::bindThread();
        if (restricted_) {
            // Before anything reads the statement's names: binding itself can reach outside.
            checkRestrictedStatement(statement, snapshot ? snapshot->catalog() : *db_.storage().catalog());
        }
        if (statement.kind == parser::StatementKind::TRANSACTION) {
            binder::BoundTransaction t;
            t.action = static_cast<binder::TransactionAction>(
                statement.as<parser::TransactionStatement>().action);
            return runTransaction(t);
        }
        // CY-72: USE of an attached creekdb database: queries run on that database.
        if (!ignoreUse_ && !restricted_ && (statement.kind == parser::StatementKind::QUERY ||
                               statement.kind == parser::StatementKind::EXPLAIN) &&
            !readsLoadFrom(statement)) {
            auto use = extension::defaultAttached();
            auto attached = use.empty() ? nullptr : extension::findAttached(use);
            if (attached && attached->dbType() == "creekdb") {
                if (!parameters.empty() || batch) {
                    throw NotImplementedException("Parameters are not supported on an attached database.");
                }
                return QueryResultImpl::fromChunk(attached->query(statement.text));
            }
        }
        if (hasCallInTransactions(statement)) {
            if (batch || snapshot) {
                throw NotImplementedException("CALL { ... } IN TRANSACTIONS cannot run in a batch.");
            }
            if (explicit_) {
                keepTransaction = true;
                throw TransactionException("CALL { ... } IN TRANSACTIONS commits on its own: it cannot run inside BEGIN TRANSACTION.");
            }
            return runInTransactions(statement, parameters);
        }
        // The transaction: the explicit one, or one for this statement.
        std::unique_ptr<storage::Transaction> own;
        storage::Transaction* txn = snapshot ? snapshot : explicit_.get();
        const bool write = writes(statement) ||
                           (statement.kind == parser::StatementKind::QUERY &&
                               callsSequenceMacro(statement, txn ? txn->catalog() : *db_.storage().catalog()));
        if (!txn && write && !batch && statement.kind == parser::StatementKind::QUERY) {
            // CW-01: a small write runs on the CPU against the host delta. When the CPU path does not take it
            // (shape, size, a GPU writer holding the gate), the GPU path below runs it.
            // KERN-B8: a write conflict it loses runs it again (runGoverned).
            if (auto result = tryCpuWrite(statement, parameters, start)) {
                return result;
            }
        }
        if (!txn) {
            // CFG-11 debug_enable_multi_writes: wait for the active writer instead of failing.
            own = !write ? db_.storage().beginReadOnly()
                         : db_.storage().beginWrite(settings_.getBool("debug_enable_multi_writes")
                                                        ? std::chrono::minutes(1)
                                                        : writeWait()); // KERN-B8
            txn = own.get();
        } else if (write && txn->isReadOnly()) {
            // The reference keeps the read-only transaction after this error.
            keepTransaction = true;
            throw TransactionException("Cannot execute write operations in a read-only transaction.");
        }
        // storage hook (TR-09): long storage loops (COPY block by block) stop on interrupt() and
        // at the statement's timeout, like the operators do.
        {
            auto state = interrupt_;
            std::optional<Clock::time_point> deadline = statementDeadline_; // OPS-06: set by runGoverned
            txn->setInterruptCheck([state, deadline, progress = activeProgress_] {
                if (progress) {
                    progress->poll(); // AP-17: COPY has no plan to report on
                }
                if (state->interrupted.load(std::memory_order_relaxed)) {
                    throw InterruptException("Query was interrupted.");
                }
                if (deadline && Clock::now() > *deadline) {
                    throw TimeoutException("Query exceeded the timeout.");
                }
            });
        }
        try {
            // A batch binds with the common type of each parameter's values across its sets.
            const auto batchTypes = batch ? batchParameterTypes(*batch) : std::map<std::string, LogicalType>{};
            // OPS-05: a read-only statement of the committed catalog may find its binding and plan cached;
            // batches and statements on a given snapshot (executeBatch, PL-52) too (KERN-O3).
            std::optional<PlanCache::Lease> lease;
            const auto cacheSize = settings_.getInt("plan_cache_size");
            if (cacheSize > 0 && !write && statement.kind == parser::StatementKind::QUERY &&
                clientTables_.empty() && callStage_ == planner::CallStage::WHOLE &&
                &txn->catalog() == db_.storage().catalog().get()) {
                try {
                    const auto key = batch ? planCacheKey(statement.text, batchTypes, batch->size())
                                           : planCacheKey(statement.text, parameters);
                    lease = planCache_->take(key, statement.text, *txn, batch ? nullptr : &parameters, batch);
                } catch (const std::exception& e) {
                    // The cache never fails a statement: without it, the statement binds and plans.
                    CREEKDB_LOG(Warn, "query", std::string("plan cache skipped: ") + e.what());
                    lease.reset();
                }
            }
            binder::BindOptions options;
            std::shared_ptr<binder::BoundStatement> bound;
            if (lease && lease->bound) {
                bound = lease->bound;
            } else {
                options = bindOptions();
                if (batch) {
                    options.batchParameters = batch; // aiwork hook: table functions bind once for all sets
                    for (const auto& [name, type] : batchTypes) {
                        options.parameterTypes.emplace(name, type);
                    }
                } else {
                    for (const auto& [name, v] : parameters) {
                        options.parameterTypes.emplace(name, v.isNull() ? LogicalType(TypeID::ANY) : v.type());
                        options.parameterValues.emplace(name, v);
                    }
                }
                binder::Binder binder(txn->catalog(), options);
                bound = binder.bind(statement);
                if (lease && lease->reason.empty()) {
                    if (binder.usedParameterValues()) {
                        lease->reason = "binding read a parameter's value";
                    } else if (bound->type != binder::StatementType::QUERY || !bound->readOnly) {
                        lease->reason = "not a read-only query";
                    } else if (bound->asOfSystemTime) {
                        lease->reason = "AS OF SYSTEM TIME";
                    } else {
                        lease->bound = bound;
                    }
                }
            }
            // temporal hook (TO-02, V22): at or after the snapshot's commit time the snapshot is the
            // state asked for, inside an explicit transaction too: no history to rebuild. A statement's
            // own snapshot may predate a commit that happened since (a race): then it rebuilds.
            const int64_t snapshotTs = txn->snapshotTs();
            const bool inExplicit = explicit_ && txn == explicit_.get();
            const bool currentIsPast = bound->asOfSystemTime && !write && *bound->asOfSystemTime >= snapshotTs &&
                                       (inExplicit || (own && snapshotTs >= db_.storage().lastCommitTs()));
            if (bound->asOfSystemTime && !currentIsPast) {
                // temporal hook (TQ-02): read the state committed at that time, bound against its
                // catalog.
                if (!own || write) {
                    throw NotImplementedException("AS OF SYSTEM TIME earlier than the transaction's snapshot runs as a "
                                                  "read-only statement outside explicit transactions.");
                }
                db_.storage().commit(*own);
                own = db_.storage().beginReadOnlyAsOf(*bound->asOfSystemTime);
                if (!own) {
                    throw RuntimeException("AS OF SYSTEM TIME: the state at that time is not "
                                           "available (history is kept for on-disk databases with "
                                           "system-versioned tables).");
                }
                txn = own.get();
                binder::Binder past(txn->catalog(), options);
                bound = past.bind(statement);
            }
            if (restricted_ && (write || !restrictedBoundAllowed(*bound))) {
                throw BinderException("Restricted connection: the statement is not a read-only query.");
            }
            if (!batch) {
                for (const auto& [name, type] : bound->parameters) {
                    if (!parameters.count(name)) {
                        throw BinderException("Parameter " + name + " not found.");
                    }
                }
            } else {
                // AP-08: a set that lacks a parameter fails as it does alone (runIsolated re-runs the sets one
                // by one, so only those sets fail); it used to run with NULL for the missing parameter.
                for (const auto& set : *batch) {
                    for (const auto& [name, type] : bound->parameters) {
                        if (!set.count(name)) {
                            throw BinderException("Parameter " + name + " not found.");
                        }
                    }
                }
            }
            struct LeaseScope {
                PlanCache::Lease*& slot;
                ~LeaseScope() { slot = nullptr; }
            } leaseScope{planLease_};
            planLease_ = lease ? &*lease : nullptr;
            // KERN-O1: a statement that plans records the tables it reads; the cached plan is versioned
            // by those alone.
            struct ReadsScope {
                const storage::Transaction* txn = nullptr;
                void stop() {
                    if (txn) {
                        txn->recordReads(false);
                        txn = nullptr;
                    }
                }
                ~ReadsScope() { stop(); }
            } readsScope;
            if (lease && !lease->plan && lease->reason.empty() && lease->record) {
                readsScope.txn = txn;
                txn->recordReads(true);
            } else if (lease) {
                lease->record = false; // nothing recorded for it
            }
            auto result = runBound(*bound, *txn, parameters, batch, msSince(start));
            readsScope.stop();
            result->displayZone = sessionZone_; // tstorage hook (TD-10)
            if (lease && result->success) {
                try {
                    planCache_->give(std::move(*lease), *txn, static_cast<size_t>(cacheSize));
                } catch (const std::exception&) {
                    // Not kept; the statement's result stands.
                }
            }
            if (own) {
                db_.storage().commit(*own);
            }
            return result;
        } catch (...) {
            if (own && own->isActive()) {
                db_.storage().rollback(*own);
            }
            throw;
        }
    } catch (const std::exception& e) {
        // EE-35: the query failed; a poisoned GPU context fails everything after it as well.
        if (gpu::checkContext()) {
            return QueryResultImpl::failure(gpu::contextLostReason() + " " + e.what());
        }
        // storage hook (TR-02): as in the reference, an error inside an explicit transaction rolls
        // the whole transaction back (no partial statement effects survive, and the following
        // COMMIT reports that no transaction is active) -- except a write attempted in a
        // read-only transaction, which leaves that transaction open.
        if (explicit_ && explicit_->isActive() && !keepTransaction) {
            try {
                db_.storage().rollback(*explicit_);
            } catch (...) {
            }
            explicit_.reset();
        }
        lastOutOfMemory_ = isOutOfDeviceMemory(e) && !committedPart_;
        lastWriteConflict_ = isWriteConflict(e);
        lastStopped_ = isStop(e);
        // KERN-O7: a batch that failed before its plan was made because binding or planning cannot take a batch
        // of this shape (NotImplementedException: the planner's batch limits; nothing that reads values).
        lastUncompiled_ = batch && !compiled_ && dynamic_cast<const NotImplementedException*>(&e);
        return QueryResultImpl::failure(e.what());
    }
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::tryCpuWrite(const parser::Statement& statement,
    const Parameters& parameters, Clock::time_point start) {
    const auto threshold = settings_.getInt("cpu_write_threshold");
    if (threshold <= 0 || !db_.storage().delta()) {
        return nullptr;
    }
    auto catalog = db_.storage().catalog();
    auto options = bindOptions();
    for (const auto& [name, v] : parameters) {
        options.parameterTypes.emplace(name, v.isNull() ? LogicalType(TypeID::ANY) : v.type());
        options.parameterValues.emplace(name, v);
    }
    std::shared_ptr<binder::BoundStatement> bound;
    try {
        binder::Binder binder(*catalog, options);
        bound = binder.bind(statement);
    } catch (const Exception&) {
        return nullptr; // the GPU path binds it again and reports the error
    }
    for (const auto& [name, type] : bound->parameters) {
        if (!parameters.count(name)) {
            return nullptr;
        }
    }
    auto plan = planCpuWrite(*bound, *catalog, options, threshold);
    if (!plan) {
        return nullptr;
    }
    // The statement's interrupt and timeout count while it waits for a checkpoint or for a key index another
    // transaction is loading (review 3, A-M4), as waiting counts on the GPU path (O5). Not while it waits for its
    // WAL sync: the commit is queued by then and cannot be taken back.
    auto check = [state = interrupt_, deadline = statementDeadline_] {
        if (state->interrupted.load(std::memory_order_relaxed)) {
            throw InterruptException("Query was interrupted.");
        }
        if (deadline && Clock::now() > *deadline) {
            throw TimeoutException("Query exceeded the timeout.");
        }
    };
    auto txn = db_.storage().beginCpuWrite(catalog, check);
    if (!txn) {
        return nullptr;
    }
    const double compileMs = msSince(start);
    const auto execStart = Clock::now();
    std::unique_ptr<QueryResultImpl> result;
    try {
        result = runCpuWrite(*plan, *txn, parameters);
    } catch (const storage::CpuPathUnavailable& e) {
        // Nothing was committed (a table past cpu_write_index_rows): the GPU path runs the statement.
        CREEKDB_LOG(Debug, "cpuwrite", "GPU path: " + e.why);
        txn->rollback();
        return nullptr;
    }
    result->compileMs = compileMs;
    result->executionMs = msSince(execStart);
    return result;
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::runInTransactions(const parser::Statement& statement, const Parameters& parameters) {
    auto options = bindOptions();
    for (const auto& [name, v] : parameters) {
        options.parameterTypes.emplace(name, v.isNull() ? LogicalType(TypeID::ANY) : v.type());
        options.parameterValues.emplace(name, v);
    }
    struct StageGuard {
        ConnectionImpl& c;
        ~StageGuard() {
            c.callStage_ = planner::CallStage::WHOLE;
            c.callRows_.reset();
        }
    } guard{*this};
    int64_t batchRows = 0;
    bool anythingAfter = false;
    // One step in a transaction of its own. Every step binds the same text against the same schema, so
    // column names agree between them.
    auto step = [&](planner::CallStage stage, std::shared_ptr<const cudf::table> rows, const processor::Schema& schema, bool write) {
        // A batch waits for another writer: a long load should not end halfway because someone else wrote.
        auto txn = write ? db_.storage().beginWrite(std::chrono::minutes(1)) : db_.storage().beginReadOnly();
        try {
            binder::Binder binder(txn->catalog(), options);
            auto bound = binder.bind(statement);
            if (bound->asOfSystemTime) {
                throw NotImplementedException("CALL { ... } IN TRANSACTIONS cannot read AS OF SYSTEM TIME.");
            }
            const auto& query = static_cast<const binder::BoundQuery&>(*bound);
            for (const auto& [name, type] : query.parameters) {
                if (!parameters.count(name)) {
                    throw BinderException("Parameter " + name + " not found.");
                }
            }
            batchRows = query.callBatchRows;
            const auto& last = query.singles[0].parts.back();
            anythingAfter = query.callPart + 1 < query.singles[0].parts.size() || query.callReading + 1 < last.reading.size() ||
                            !last.projection.items.empty();
            callStage_ = stage;
            callRows_ = std::move(rows);
            callSchema_ = schema;
            const auto baseline = constraintBaseline(*txn); // CN-01..CN-03, per batch
            auto result = runQuery(query, *txn, parameters, nullptr, false, nullptr, nullptr, false);
            if (write) {
                checkConstraints(*txn, baseline, options);
            }
            db_.storage().commit(*txn);
            return result;
        } catch (...) {
            if (txn->isActive()) {
                db_.storage().rollback(*txn);
            }
            throw;
        }
    };
    auto schemaOf = [](const QueryResultImpl& r) {
        processor::Schema schema;
        for (size_t i = 0; i < r.names.size(); i++) {
            schema.add(r.names[i], r.types[i]);
        }
        return schema;
    };
    // The rows up to the call. They wait in host memory, one piece per batch.
    auto before = step(planner::CallStage::BEFORE_CALL, nullptr, {}, false);
    const auto rowSchema = schemaOf(*before);
    std::shared_ptr<const cudf::table> rows = before->releaseDevice();
    std::vector<processor::HostTable> pieces;
    const cudf::size_type total = rows->num_rows();
    for (cudf::size_type at = 0; at < total;) {
        const auto end = static_cast<cudf::size_type>(std::min<int64_t>(int64_t{at} + batchRows, total));
        pieces.emplace_back(cudf::slice(rows->view(), {at, end})[0]);
        at = end;
    }
    auto noRows = pieces.empty() ? rows : nullptr;
    rows.reset();
    // A transaction per batch. What a batch committed stays if a later one fails.
    processor::Schema outSchema;
    std::vector<processor::HostTable> outPieces;
    std::unique_ptr<cudf::table> last;
    const size_t batches = std::max<size_t>(pieces.size(), 1);
    for (size_t b = 0; b < batches; b++) {
        std::shared_ptr<const cudf::table> input = pieces.empty() ? noRows : std::shared_ptr<const cudf::table>(pieces[b].toDevice());
        auto result = step(planner::CallStage::CALL_BATCH, std::move(input), rowSchema, true);
        committedPart_ = true;
        outSchema = schemaOf(*result);
        if (anythingAfter) {
            auto table = result->releaseDevice();
            if (b + 1 == batches && outPieces.empty()) {
                last = std::move(table);
            } else {
                outPieces.emplace_back(table->view());
            }
        }
    }
    if (!anythingAfter) {
        return emptyResult();
    }
    // What follows reads the rows of all batches.
    std::shared_ptr<const cudf::table> all;
    if (last) {
        all = std::move(last);
    } else {
        std::vector<std::unique_ptr<cudf::table>> tables;
        std::vector<cudf::table_view> views;
        for (const auto& piece : outPieces) {
            tables.push_back(piece.toDevice());
            views.push_back(tables.back()->view());
        }
        all = cudf::concatenate(views, gpu::stream());
    }
    return step(planner::CallStage::AFTER_CALL, std::move(all), outSchema, false);
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::runTransaction(const binder::BoundTransaction& t) {
    using A = binder::TransactionAction;
    switch (t.action) {
    case A::BEGIN_READ_WRITE:
    case A::BEGIN_READ_ONLY:
        if (explicit_) {
            throw TransactionException("Connection already has an active transaction. Cannot start "
                                       "a transaction within another one.");
        }
        explicit_ = t.action == A::BEGIN_READ_ONLY ? db_.storage().beginReadOnly()
                                                   : db_.storage().beginWrite(writeWait()); // KERN-B8
        db_.storage().watchIdle(*explicit_); // G-8: idle_in_transaction_timeout
        return emptyResult();
    case A::COMMIT:
    case A::ROLLBACK: {
        if (!explicit_) {
            throw TransactionException("No active transaction for " +
                                       std::string(t.action == A::COMMIT ? "COMMIT" : "ROLLBACK") +
                                       ".");
        }
        auto txn = std::move(explicit_);
        if (t.action == A::COMMIT) {
            db_.storage().commit(*txn);
        } else {
            db_.storage().rollback(*txn);
        }
        return emptyResult();
    }
    case A::CHECKPOINT:
        if (explicit_) {
            throw TransactionException("Found active transaction for CHECKPOINT.");
        }
        db_.storage().checkpoint();
        return emptyResult();
    }
    return emptyResult();
}

// Kept for SHOW_WARNINGS, at most warning_limit of them.
void ConnectionImpl::keepWarnings(uint64_t queryId, const std::vector<storage::CopyWarning>& warnings) {
    auto limit = static_cast<size_t>(settings_.getInt("warning_limit"));
    std::lock_guard lock(warnings_.mutex);
    for (const auto& w : warnings) {
        if (warnings_.rows.size() >= limit) {
            break;
        }
        warnings_.rows.push_back({queryId, w.message, w.file, w.line, w.record});
    }
}

void ConnectionImpl::runScript(const std::string& text, storage::Transaction& txn,
    const binder::BindOptions& options, const Parameters& parameters) {
    for (const auto& statement : parser::parse(text)) {
        binder::Binder binder(txn.catalog(), options);
        auto bound = binder.bind(*statement);
        auto r = runBound(*bound, txn, parameters, nullptr, 0);
        if (!r->success) {
            throw RuntimeException(r->errorMessage);
        }
    }
}

std::string ConnectionImpl::exportDatabase(const binder::BoundExportDatabase& e, storage::Transaction& txn) {
    namespace fs = std::filesystem;
    if (e.path.empty()) {
        throw BinderException("EXPORT DATABASE needs a directory.");
    }
    if (fs::exists(e.path) && !fs::is_empty(e.path)) {
        throw RuntimeException("Directory " + e.path + " already exists and is not empty.");
    }
    fs::create_directories(e.path);
    auto plan = planExport(txn, e.path, e.extension, e.options, e.writeOptions, e.plainTemporal);
    auto write = [&](const char* name, const std::string& text) {
        std::ofstream out(fs::path(e.path) / name, std::ios::binary);
        out << text;
        if (!out) {
            throw RuntimeException("Cannot write " + (fs::path(e.path) / name).string() + ".");
        }
    };
    if (e.schemaOnly) {
        write("schema.cypher", plan.schemaScript);
        return "Exported the schema of the database successfully.";
    }
    auto options = bindOptions();
    for (const auto& statement : plan.copyStatements) {
        runScript(statement, txn, options, {});
    }
    write("copy.cypher", plan.copyScript);
    write("index.cypher", plan.indexScript);
    // Last: a directory with schema.cypher is a finished export. A COPY TO that failed leaves no
    // half that imports as an empty database (review M2).
    write("schema.cypher", plan.schemaScript);
    return "Exported database successfully.";
}

std::string ConnectionImpl::importDatabase(const binder::BoundImportDatabase& i, storage::Transaction& txn) {
    namespace fs = std::filesystem;
    if (!fs::exists(fs::path(i.path) / "schema.cypher")) {
        throw RuntimeException("Directory " + i.path +
                               " holds no exported database (no schema.cypher: not an export, or one that failed).");
    }
    auto options = bindOptions();
    options.importDirectory = i.path;
    auto read = [&](const char* name) {
        std::ifstream in(fs::path(i.path) / name, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    try {
        for (const char* script : {"schema.cypher", "copy.cypher", "index.cypher"}) {
            runScript(read(script), txn, options, {});
        }
    } catch (const std::exception& e) {
        throw RuntimeException(std::string("Import database failed: ") + e.what());
    }
    return "Imported database successfully.";
}

void ConnectionImpl::applyTemporalSetting(const std::string& option, const Value& value, storage::Transaction& txn) {
    std::string name = option;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
    if (name == "timezone") {
        if (value.isNull() || value.type().id() != TypeID::STRING) {
            throw BinderException("timezone must be a string such as 'Asia/Shanghai'.");
        }
        sessionZone_ = storage::findTimeZone(value.str());
        return;
    }
    if (name != "history_retention") {
        return;
    }
    std::optional<catalog::IntervalSpec> spec;
    if (!(value.type().id() == TypeID::STRING && value.str().empty())) {
        EvalContext ctx;
        auto interval = evaluateConstant(*expr::cast(expr::literal(value), LogicalType(TypeID::INTERVAL)), ctx);
        spec = catalog::IntervalSpec{interval.children()[0].get<int32_t>(), interval.children()[1].get<int32_t>(),
            interval.children()[2].get<int64_t>()};
    }
    // Review M3 (2026-11-10): a catalog change of this statement's transaction, so it rolls back with an
    // explicit transaction and is refused in a read-only one, like any other write.
    if (txn.isReadOnly()) {
        throw TransactionException("Cannot execute write operations in a read-only transaction.");
    }
    txn.catalogForWrite().setDefaultHistoryRetention(spec);
}

static storage::ReadOptions readOptions(const binder::BoundCopyFrom& copy) {
    auto options = processor::readOptions(copy.options);
    options.byColumn = copy.byColumn;
    return options;
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::runQuery(const binder::BoundQuery& query,
    storage::Transaction& txn, const Parameters& parameters, const std::vector<Parameters>* batch,
    bool profile, std::string* planText, std::vector<OperatorProfile>* profileOut, bool explainOnly,
    bool logical) {
    auto compileStart = Clock::now();
    processor::StorageReader reader(txn);
    // OPS-05: the statement's cached plan, or where to leave the one made here (top-level query only).
    auto* lease = std::exchange(planLease_, nullptr);
    // The parameter table of a batch: q, then one column per parameter ($name); every set has every parameter of
    // the statement (checked in run), a NULL value stays NULL.
    // Built for every execution: a cached plan reads it from the ExecContext (KERN-O3).
    std::shared_ptr<const cudf::table> parameterTable;
    processor::Schema parameterSchema;
    if (batch) {
        std::map<std::string, LogicalType> types;
        for (const auto& [name, type] : query.parameters) {
            types[name] = type.id() == TypeID::ANY ? LogicalType(TypeID::INT64) : type;
        }
        parameterSchema.add(processor::BATCH_COLUMN, TypeID::INT64);
        std::vector<std::unique_ptr<cudf::column>> columns;
        auto n = static_cast<cudf::size_type>(batch->size());
        columns.push_back(processor::sequenceColumn(n));
        for (const auto& [name, type] : types) {
            std::vector<Value> values;
            values.reserve(batch->size());
            for (const auto& set : *batch) {
                auto it = set.find(name);
                values.push_back(it == set.end() || it->second.isNull() ? Value::null(type) : it->second);
            }
            columns.push_back(processor::makeColumn(values, type));
            parameterSchema.add("$" + name, type);
        }
        parameterTable = std::make_shared<cudf::table>(std::move(columns));
    }
    planner::Plan plan;
    planner::PlanOptions options;
    if (lease && lease->plan) {
        plan = std::move(*lease->plan);
        lease->plan.reset();
        plan.root->resetForReuse();
    } else {
        options.reader = &reader;
        options.parameters = &parameters;
        options.optimize = settings_.getBool("enable_plan_optimizer");
        options.placement = settings_.getString("device_placement");
        options.semiMasks = settings_.getBool("enable_semi_mask");
        options.memoryBudget = settings_.getInt("gpu_memory_limit");
        options.intersect = settings_.getBool("enable_wcoj");
        options.streams = static_cast<int>(settings_.getInt("gpu_streams"));
        options.devices = parseDevices(settings_.getString("gpu_devices"));
        options.zoneMaps = settings_.getBool("enable_zone_map");
        options.recursiveFactor = static_cast<double>(settings_.getInt("recursive_pattern_factor")) / 100.0;
        options.sparseFrontierThreshold = settings_.getInt("sparse_frontier_threshold");
        options.callStage = callStage_;
        options.callRows = callRows_;
        options.callSchema = callSchema_;
        if (batch) {
            options.parameterTable = parameterTable;
            options.parameterSchema = parameterSchema;
            options.batchSize = static_cast<int64_t>(batch->size());
        }
        plan = planner::planQuery(query, options);
        if (lease) {
            lease->planned = true;
        }
    }
    double compileMs = msSince(compileStart);
    compiled_ = true; // KERN-O7: what fails from here on is not a binding or planning failure
    if (planText) {
        *planText = logical ? plan.root->printLogical() : plan.root->printTree(false);
    }
    if (explainOnly) {
        auto r = std::make_unique<QueryResultImpl>();
        r->compileMs = compileMs;
        return r;
    }
    processor::ExecContext ctx;
    ctx.reader = &reader;
    ctx.transaction = &txn;
    auto tableNames = tableNamesOf(txn.catalog());
    ctx.tableNames = &tableNames;
    TransactionSequences sequences(txn);
    ctx.sequences = static_cast<SequenceSource*>(&sequences);
    ctx.parameters = &parameters;
    ctx.batchSize = batch ? static_cast<int64_t>(batch->size()) : 0;
    ctx.parameterTable = parameterTable;
    ctx.profile = profile;
    ctx.plan = plan.root.get();
    ctx.setInterruptState(interrupt_);
    if (governed_) {
        ctx.setDeadline(statementDeadline_); // OPS-06: the statement's, which started before
    } else {
        ctx.setTimeout(static_cast<uint64_t>(settings_.getInt("timeout")));
    }
    ctx.priority = priorityLevel();
    ctx.memoryAccount = gpu::currentQueryMemoryAccount();
    // expression hook: session RNG seed (SETSEED writes through sessionSeed).
    ctx.rngSeed = rngSeed_;
    ctx.sessionSeed = &rngSeed_;
    // expression hook: EE-12.
    // CREEKDB_FORCE_JIT: every expression shape compiled at first use, so that a test suite or a sanitizer
    // sweep runs the fused kernels too (scripts/gpu_sanitize.sh --force-jit).
    static const bool forceJit = std::getenv("CREEKDB_FORCE_JIT") != nullptr;
    ctx.jitThreshold = !settings_.getBool("gpu_jit") ? -1 : forceJit ? 0 : settings_.getInt("gpu_jit_threshold");
    ctx.memoryBudget = settings_.getInt("gpu_memory_limit");
    ctx.factorize = settings_.getBool("enable_factorization");
    ctx.deterministic = settings_.getBool("gpu_deterministic");
    ctx.warnings = [this, queryId = uint64_t{0}](const std::vector<storage::CopyWarning>& skipped) mutable {
        // TF-03: LOAD FROM reports what IGNORE_ERRORS skipped like COPY does.
        queryId = queryId ? queryId : ++copyCount_;
        keepWarnings(queryId, skipped);
    };
    ctx.semiMask = settings_.getBool("enable_semi_mask");
    ctx.checkMapKeys = !settings_.getBool("disable_map_key_check");
    ctx.queryTimestamp = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch())
                             .count();
    const bool progressBar = progress_ && settings_.getBool("progress_bar");
    if (progressBar || activeProgress_) {
        std::function<uint64_t(const processor::PhysicalOperator&)> count = [&](const processor::PhysicalOperator& op) {
            uint64_t n = 1;
            for (size_t i = 0; i < op.numChildren(); i++) {
                n += count(op.child(i));
            }
            return n;
        };
        const uint64_t total = count(*plan.root);
        if (activeProgress_) {
            activeProgress_->setOperators(total);
            ctx.chunkProduced = [tracker = activeProgress_](uint64_t rows) { tracker->rows(rows); };
        }
        ctx.operatorFinished = [callback = progressBar ? progress_ : nullptr, tracker = activeProgress_, total,
                                   done = std::make_shared<std::atomic<uint64_t>>(0)] {
            const uint64_t finished = done->fetch_add(1) + 1;
            if (callback) {
                callback(std::min(finished, total), total);
            }
            if (tracker) {
                tracker->operatorFinished();
            }
        };
    }
    auto execStart = Clock::now();
    // EE-22: at most so many queries at once; storage::MemoryGovernor (run) sees to the memory.
    auto ticket = processor::QueryAdmission::instance().enter(ctx);
    auto chunk = processor::collectResult(*plan.root, ctx);
    gpu::stream().sync();
    if (activeProgress_) {
        activeProgress_->finished();
    }
    double execMs = msSince(execStart);
    if (planText && profile) {
        *planText = plan.root->printTree(true);
    }
    if (profileOut) {
        profileOut->clear();
        collectProfile(*plan.root, 0, *profileOut);
    }
    chunk.names = plan.names;
    auto result = QueryResultImpl::fromChunk(std::move(chunk));
    result->compileMs = compileMs;
    result->planMs = compileMs;
    result->executionMs = execMs;
    if (lease) {
        releaseAfterRun(*plan.root);
        lease->plan = std::make_unique<planner::Plan>(std::move(plan));
    }
    return result;
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::explainStatement(const binder::BoundExplain& e,
    storage::Transaction& txn, const Parameters& parameters) {
    using T = binder::StatementType;
    const bool logical = e.kind == binder::ExplainKind::LOGICAL;
    const bool profile = e.kind == binder::ExplainKind::PROFILE;
    auto& statement = *e.statement;
    planner::StatementProfile measured;
    if (profile) {
        // The statement runs, as a PROFILE of a query does.
        auto& counters = gpu::transferCounters();
        const uint64_t moved = counters.toDevice + counters.toHost;
        lastPartitionMs_ = 0;
        auto start = Clock::now();
        auto inner = runBound(statement, txn, parameters, nullptr, 0);
        measured.ms = msSince(start);
        measured.moved = counters.toDevice + counters.toHost - moved;
        measured.partitionMs = lastPartitionMs_;
        if (statement.type == T::COPY_FROM && inner->numRows() == 1) {
            auto text = inner->value(0, 0).toString();
            measured.rows = std::strtoull(text.c_str(), nullptr, 10);
        }
    }
    const auto* p = profile ? &measured : nullptr;
    auto queryPlan = [&](const binder::BoundQuery& query) {
        std::string text;
        std::vector<OperatorProfile> ops;
        runQuery(query, txn, parameters, nullptr, false, &text, &ops, true, logical);
        return text;
    };
    std::string text;
    switch (statement.type) {
    case T::COPY_FROM: {
        const auto& c = static_cast<const binder::BoundCopyFrom&>(statement);
        text = planner::copyPlanText(c, txn.catalog(), logical, c.query ? queryPlan(*c.query) : "", p);
        break;
    }
    case T::COPY_TO: {
        const auto& c = static_cast<const binder::BoundCopyTo&>(statement);
        text = planner::statementPlanText("CopyTo", "'" + c.path + "'", "GPU", logical, queryPlan(*c.query), p);
        break;
    }
    case T::CREATE_TABLE_AS: {
        const auto& c = static_cast<const binder::BoundCreateTableAs&>(statement);
        text = planner::statementPlanText("CreateTableAs", c.node ? c.nodeDef.name : c.relDef.name, "GPU", logical,
            c.query && !c.exists ? queryPlan(*c.query) : "", p);
        break;
    }
    case T::DDL:
        text = planner::statementPlanText("Ddl", static_cast<const binder::BoundDdl&>(statement).description, "HOST",
            logical, "", p);
        break;
    case T::SET_CONFIG: {
        const auto& c = static_cast<const binder::BoundSetConfig&>(statement);
        text = planner::statementPlanText("SetConfig", c.option + " = " + c.value.toString(), "HOST", logical, "", p);
        break;
    }
    default: text = planner::statementPlanText("Statement", "", "HOST", logical, "", p); break;
    }
    if (profile) {
        text += "execution time: " + std::to_string(measured.ms) + " ms\n";
    }
    processor::Schema s;
    s.add(profile ? "profile" : logical ? "logical plan" : "physical plan", TypeID::STRING);
    auto result = QueryResultImpl::fromChunk(processor::chunkFromRows(s, {{Value(text)}}));
    result->planText = text;
    result->executionMs = measured.ms;
    return result;
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::runBound(binder::BoundStatement& bound,
    storage::Transaction& txn, const Parameters& parameters, const std::vector<Parameters>* batch,
    double compileMs) {
    if (bound.readOnly || txn.isReadOnly() || bound.type == binder::StatementType::TRANSACTION) {
        return runBoundStatement(bound, txn, parameters, batch, compileMs);
    }
    // CN-01..CN-03: what the statement wrote, checked before it counts.
    const auto baseline = constraintBaseline(txn);
    auto result = runBoundStatement(bound, txn, parameters, batch, compileMs);
    if (result->success && txn.isActive()) {
        checkConstraints(txn, baseline, bindOptions());
    }
    return result;
}

std::unique_ptr<QueryResultImpl> ConnectionImpl::runBoundStatement(binder::BoundStatement& bound,
    storage::Transaction& txn, const Parameters& parameters, const std::vector<Parameters>* batch,
    double compileMs) {
    using T = binder::StatementType;
    auto start = Clock::now();
    std::unique_ptr<QueryResultImpl> result;
    switch (bound.type) {
    case T::QUERY: {
        std::vector<OperatorProfile> profile;
        result = runQuery(static_cast<binder::BoundQuery&>(bound), txn, parameters, batch, false,
            nullptr, &profile, false);
        result->profile = std::move(profile);
        break;
    }
    case T::EXPLAIN: {
        auto& e = static_cast<binder::BoundExplain&>(bound);
        if (e.statement->type != T::QUERY) {
            return explainStatement(e, txn, parameters);
        }
        bool profile = e.kind == binder::ExplainKind::PROFILE;
        std::string text;
        std::vector<OperatorProfile> ops;
        auto r = runQuery(static_cast<binder::BoundQuery&>(*e.statement), txn, parameters, batch,
            profile, &text, &ops, !profile, e.kind == binder::ExplainKind::LOGICAL);
        processor::Schema s;
        // EXPLAIN LOGICAL shows the same tree: the planner builds the physical plan directly.
        s.add(profile ? "profile" : e.kind == binder::ExplainKind::LOGICAL ? "logical plan" : "physical plan",
            TypeID::STRING);
        result = QueryResultImpl::fromChunk(processor::chunkFromRows(s, {{Value(text)}}));
        result->planText = text;
        result->profile = std::move(ops);
        result->compileMs = r->compileMs;
        result->executionMs = r->executionMs;
        return result;
    }
    case T::DDL: {
        auto& d = static_cast<binder::BoundDdl&>(bound);
        result = messageResult(d.apply(txn));
        if (d.fillDefault) {
            // ALTER ... ADD p DEFAULT <non-constant>: evaluate it for every existing node.
            processor::StorageReader reader(txn);
            processor::ExecContext ctx;
            ctx.reader = &reader;
            ctx.transaction = &txn;
            TransactionSequences sequences(txn);
            ctx.sequences = static_cast<SequenceSource*>(&sequences);
            auto pid = txn.catalog().getTable(d.fillTable).getProperty(d.fillProperty).id;
            auto value = processor::physicalExpr(d.fillDefault, processor::Schema{});
            for (uint32_t s = 0; s < txn.numSegments(d.fillTable); s++) {
                auto ids = txn.readSegment(d.fillTable, s, {processor::ID_COLUMN});
                if (ids.numRows() == 0) {
                    continue;
                }
                auto values = value->evaluate(ids, ctx);
                txn.updateProperty(d.fillTable, ids.table->view().column(0), pid, values->view());
            }
        }
        break;
    }
    case T::CREATE_TABLE_AS: {
        auto& c = static_cast<binder::BoundCreateTableAs&>(bound);
        auto name = c.node ? c.nodeDef.name : c.relDef.name;
        if (c.exists) {
            result = messageResult("Table " + name + " already exists.");
            break;
        }
        auto rows = runQuery(*c.query, txn, parameters, nullptr, false, nullptr, nullptr, false);
        auto device = rows->releaseDevice();
        auto id = c.node ? txn.createNodeTable(c.nodeDef) : txn.createRelTable(c.relDef);
        auto copied = txn.copyFrom(id, device->view());
        result = messageResult("Table " + name + " has been created with " + std::to_string(copied.rowsCopied) +
                               " tuples.");
        break;
    }
    case T::COPY_FROM: {
        auto& c = static_cast<binder::BoundCopyFrom&>(bound);
        const auto& table = txn.catalog().getTable(c.table);
        std::vector<catalog::property_id_t> props;
        for (const auto& name : c.columns) {
            props.push_back(table.getProperty(name).id);
        }
        auto relConnection = catalog::INVALID_TABLE_ID;
        if (table.isRel()) {
            std::string from, to;
            for (const auto& [n, v] : c.options) {
                if (lower(n) == "from") {
                    from = v.toString();
                } else if (lower(n) == "to") {
                    to = v.toString();
                }
            }
            if (!from.empty() || !to.empty()) {
                const auto* conn = table.findConnection(txn.catalog().getTable(from).id,
                    txn.catalog().getTable(to).id);
                if (!conn) {
                    throw CopyException("Table " + table.name + " has no connection from " + from +
                                        " to " + to + ".");
                }
                relConnection = conn->id;
            } else if (table.connections.size() > 1) {
                throw CopyException("The table " + table.name +
                                    " has multiple FROM and TO pairs defined in the schema. A "
                                    "specific pair of FROM and TO options is expected when "
                                    "copying data into the " + table.name + " table.");
            }
        }
        storage::CopyResult copied;
        if (c.changelog) { // tstorage hook (TU-08)
            if (c.query) {
                auto rows = runQuery(*c.query, txn, parameters, nullptr, false, nullptr, nullptr, false);
                auto device = rows->releaseDevice();
                copied = txn.copyChangelog(c.table, device->view(), props, relConnection);
            } else {
                copied = txn.copyChangelog(c.table, c.files, readOptions(c), props, relConnection);
            }
        } else if (c.query) {
            auto rows = runQuery(*c.query, txn, parameters, nullptr, false, nullptr, nullptr, false);
            auto device = rows->releaseDevice();
            copied = txn.copyFrom(c.table, device->view(), props, relConnection,
                readOptions(c).csv.ignoreErrors);
        } else if (c.source) {
            // A client table, an attached database's table, a table function.
            processor::StorageReader reader(txn);
            processor::ExecContext ctx;
            ctx.reader = &reader;
            ctx.transaction = &txn;
            ctx.setInterruptState(interrupt_);
            auto rows = c.source->produce(ctx);
            copied = txn.copyFrom(c.table, rows.table->view(), props, relConnection);
        } else {
            copied = txn.copyFrom(c.table, c.files, readOptions(c), props, relConnection);
        }
        // PL-16: PARTITIONER: the adjacency of the new rels, grouped by FROM and TO node, now.
        if (table.isRel() && copied.rowsCopied > 0) {
            auto partition = Clock::now();
            auto conn = relConnection != catalog::INVALID_TABLE_ID ? relConnection : table.connections.at(0).id;
            (void)txn.topology(conn);
            lastPartitionMs_ = msSince(partition);
        }
        if (!copied.warnings.empty()) {
            keepWarnings(++copyCount_, copied.warnings);
        }
        result = messageResult(std::to_string(copied.rowsCopied) + " tuples have been copied to the " +
                               table.name + " table." +
                               (copied.warnings.empty() ? std::string()
                                                        : " " + std::to_string(copied.warnings.size()) +
                                                              " warnings encountered during copy. Use 'CALL "
                                                              "show_warnings() RETURN *' to view the actual "
                                                              "warnings."));
        break;
    }
    case T::COPY_TO: {
        // storage hook (OP-29): the query's rows go to storage::FileWriter.
        auto& c = static_cast<binder::BoundCopyTo&>(bound);
        auto rows = runQuery(*c.query, txn, parameters, nullptr, false, nullptr, nullptr, false);
        auto device = rows->releaseDevice();
        storage::WriteOptions w = processor::fileWriteOptions(c.options);
        Chunk chunk;
        chunk.table = std::move(device);
        chunk.names = c.query->outputNames;
        chunk.types = c.query->outputTypes;
        storage::FileWriter writer(c.path, chunk.names, chunk.types, w);
        writer.write(chunk);
        writer.close();
        result = emptyResult();
        break;
    }
    case T::EXPORT_DATABASE:
        result = messageResult(exportDatabase(static_cast<binder::BoundExportDatabase&>(bound), txn));
        break;
    case T::IMPORT_DATABASE:
        result = messageResult(importDatabase(static_cast<binder::BoundImportDatabase&>(bound), txn));
        break;
    case T::SET_CONFIG: {
        auto& s = static_cast<binder::BoundSetConfig&>(bound);
        applyTemporalSetting(s.option, s.value, txn); // tstorage hook (TD-09, TD-10); may refuse the value
        applySetting(s.option, s.value);
        result = emptyResult();
        break;
    }
    case T::TRANSACTION:
        return runTransaction(static_cast<binder::BoundTransaction&>(bound));
    default: throw NotImplementedException("This statement is not supported yet.");
    }
    result->compileMs += compileMs;
    result->bindMs = compileMs;
    if (bound.type != T::QUERY) {
        result->executionMs = msSince(start);
    }
    return result;
}

} // namespace main

// ---- public API ------------------------------------------------------------------------------

PreparedStatement::PreparedStatement(std::unique_ptr<main::PreparedStatementImpl> impl)
    : impl_(std::move(impl)) {}
PreparedStatement::~PreparedStatement() = default;
bool PreparedStatement::isSuccess() const {
    return impl_->success;
}
const std::string& PreparedStatement::getErrorMessage() const {
    return impl_->errorMessage;
}

Connection::Connection(Database* database)
    : database_(database), async_(std::make_unique<main::AsyncRunner>()) {
    impl_ = std::make_unique<main::ConnectionImpl>(database->impl(), async_->interruptState());
}
Connection::~Connection() {
    if (async_->started()) {
        interrupt();
        async_.reset(); // waits, while the session is still there
    } else if (!async_->runningOnThisThread()) {
        // A-2: another thread may be inside a statement of this connection; it ends, then we go.
        interrupt();
        async_->waitIdle();
    }
}
bool Connection::isRunningOnThisThread() const {
    return async_ && async_->runningOnThisThread();
}

// Once a connection has async calls, its synchronous calls wait their turn behind them.
std::unique_ptr<QueryResult> Connection::query(std::string_view query) {
    return async_->call([&] { return impl_->query(query); });
}
std::unique_ptr<PreparedStatement> Connection::prepare(std::string_view query) {
    return async_->call([&] { return impl_->prepare(query); });
}
std::unique_ptr<QueryResult> Connection::execute(PreparedStatement* statement,
    const Parameters& parameters) {
    return async_->call([&] { return impl_->execute(*statement, parameters); });
}
std::unique_ptr<QueryResult> Connection::executeBatch(PreparedStatement* statement,
    const std::vector<Parameters>& parameterSets) {
    return async_->call([&] { return impl_->executeBatch(*statement, parameterSets); });
}
std::future<std::unique_ptr<QueryResult>> Connection::queryAsync(std::string query) {
    return async_->submit([this, baseline = async_->interruptState()->requests.load(), query = std::move(query)] {
        impl_->setInterruptBaseline(baseline);
        return impl_->query(query);
    });
}
std::future<std::unique_ptr<QueryResult>> Connection::executeAsync(PreparedStatement* statement,
    Parameters parameters) {
    return async_->submit([this, baseline = async_->interruptState()->requests.load(), statement, parameters = std::move(parameters)] {
        impl_->setInterruptBaseline(baseline);
        return impl_->execute(*statement, parameters);
    });
}
std::future<std::unique_ptr<QueryResult>> Connection::executeBatchAsync(PreparedStatement* statement,
    std::vector<Parameters> parameterSets) {
    return async_->submit([this, baseline = async_->interruptState()->requests.load(), statement, sets = std::move(parameterSets)] {
        impl_->setInterruptBaseline(baseline);
        return impl_->executeBatch(*statement, sets);
    });
}
void Connection::resetSession() {
    async_->call([&] {
        const bool restricted = impl_->restricted(); // one way: a new session stays restricted
        impl_ = std::make_unique<main::ConnectionImpl>(database_->impl(), async_->interruptState());
        impl_->setPooled(); // only ConnectionPool calls this
        if (restricted) {
            impl_->setRestricted();
        }
    });
}
void Connection::setRestricted() {
    async_->call([&] { impl_->setRestricted(); });
}
bool Connection::isRestricted() const {
    return async_->call([&] { return impl_->restricted(); });
}
void Connection::setQueryTimeout(uint64_t timeoutMs) {
    async_->call([&] { impl_->setTimeout(timeoutMs); });
}
bool Connection::inTransaction() const {
    return async_->call([&] { return impl_->inTransaction(); });
}
void Connection::setProgressCallback(std::function<void(uint64_t, uint64_t)> callback) {
    async_->call([&] { impl_->setProgressCallback(std::move(callback)); });
}
void Connection::setProgressHandler(std::function<bool(const QueryProgress&)> handler) {
    async_->call([&] { impl_->setProgressHandler(std::move(handler)); });
}
void Connection::registerTable(const std::string& name, std::unique_ptr<cudf::table> table,
    std::vector<std::string> columnNames, std::vector<LogicalType> columnTypes) {
    if (static_cast<size_t>(table->num_columns()) != columnNames.size() ||
        static_cast<size_t>(table->num_columns()) != columnTypes.size()) {
        throw BinderException("registerTable needs one name and one type per column.");
    }
    Chunk chunk;
    chunk.table = std::move(table);
    chunk.names = std::move(columnNames);
    chunk.types = std::move(columnTypes);
    async_->call([&] { impl_->registerTable(name, std::move(chunk)); });
}
void Connection::registerArrow(const std::string& name, const ArrowSchema& schema, const ArrowArray& array) {
    async_->call([&] { impl_->registerTable(name, extension::chunkFromArrowHost(schema, array)); });
}
void Connection::registerArrowDevice(const std::string& name, const ArrowSchema& schema, const ArrowDeviceArray& array) {
    async_->call([&] { impl_->registerTable(name, extension::chunkFromArrowDevice(schema, array)); });
}
void Connection::unregisterTable(const std::string& name) {
    async_->call([&] { impl_->unregisterTable(name); });
}
void Connection::interrupt() {
    auto& state = *async_->interruptState();
    state.requests.fetch_add(1);
    state.interrupted = true;
}
// expression hook: FN-UDF, see expression/udf.h.
void Connection::createValueFunction(std::string_view name, std::vector<LogicalType> params, LogicalType result,
    ValueUdf f, UdfOptions options) {
    udf::createValueFunction(&impl_->database(), name, std::move(params), std::move(result), std::move(f), options);
    impl_->database().moduleState().get<main::PlanCache>("plan_cache")->clear(); // OPS-05: plans bound to the old one
}
void Connection::createVectorizedFunction(std::string_view name, std::vector<LogicalType> params,
    LogicalType result, VectorizedUdf f, UdfOptions options) {
    udf::createHostFunction(&impl_->database(), name, std::move(params), std::move(result), std::move(f), options);
    impl_->database().moduleState().get<main::PlanCache>("plan_cache")->clear(); // OPS-05: plans bound to the old one
}
void Connection::createCudaFunction(std::string_view name, std::vector<LogicalType> params, LogicalType result,
    std::string source, std::string entry) {
    udf::createCudaFunction(&impl_->database(), name, std::move(params), std::move(result), std::move(source),
        std::move(entry));
    impl_->database().moduleState().get<main::PlanCache>("plan_cache")->clear(); // OPS-05: plans bound to the old one
}
void Connection::dropFunction(std::string_view name) {
    udf::dropFunction(&impl_->database(), name);
    impl_->database().moduleState().get<main::PlanCache>("plan_cache")->clear(); // OPS-05: plans bound to the old one
}

} // namespace creekdb
