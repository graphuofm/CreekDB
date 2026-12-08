#include "main/plan_cache.h"

#include "processor/operator/aggregate.h"
#include "processor/operator/extend.h"
#include "processor/operator/filter.h"
#include "processor/operator/hash_join.h"
#include "processor/operator/index_lookup.h"
#include "processor/operator/intersect.h"
#include "processor/operator/order_by.h"
#include "processor/operator/projection.h"
#include "processor/operator/recursive_extend.h"
#include "processor/operator/scan.h"
#include "processor/operator/semi_mask.h"
#include "processor/operator/shared.h"
#include "processor/operator/source.h"
#include "processor/operator/unwind.h"
#include "processor/table_function.h"
#include "temporal/temporal_extend.h"
#include "temporal/valid_extend.h"
#include "expression/function_registry.h"
#include "storage/transaction.h"

namespace creekdb::main {

bool PlanCache::Version::admits(const Version& now) const {
    if (catalog != now.catalog || functions != now.functions || tables.size() != now.tables.size()) {
        return false;
    }
    for (size_t i = 0; i < tables.size(); i++) {
        const auto& then = tables[i];
        const auto& current = now.tables[i];
        if (then.id != current.id || then.data != current.data) {
            return false;
        }
        // KERN-O2: statistics came from the rows; a table that grew or shrank by more than a factor of two
        // (through either write path) is planned again. A factor rather than fixed buckets: rows going back
        // and forth around one boundary do not replan every time.
        if (current.rows > 2 * then.rows || then.rows > 2 * current.rows) {
            return false;
        }
    }
    return true;
}

// KERN-O6: whether a plan made for these estimates' classes stays for this execution's values.
static bool estimatesHold(const std::vector<planner::ParameterEstimate>& estimates,
    const std::unordered_map<std::string, Value>* parameters,
    const std::vector<std::unordered_map<std::string, Value>>* batch) {
    for (const auto& e : estimates) {
        if (!e.holds(batch ? e.fractionOf(*batch) : parameters ? e.fractionOf(*parameters) : std::nullopt)) {
            return false;
        }
    }
    return true;
}

static PlanCache::Version takenVersion(const storage::Transaction& txn) {
    PlanCache::Version v;
    v.catalog = txn.catalog().version();
    v.functions = FunctionRegistry::instance().userFunctionGeneration();
    return v;
}

PlanCache::Lease PlanCache::take(const std::string& key, const std::string& query, const storage::Transaction& txn,
    const std::unordered_map<std::string, Value>* parameters,
    const std::vector<std::unordered_map<std::string, Value>>* batch) {
    Lease lease;
    lease.key = key;
    lease.query = query;
    // Read before binding: a function replaced after this point makes the version this execution gives
    // back an old one (KERN-O15).
    lease.version = takenVersion(txn);
    lease.record = true;
    std::lock_guard lock(mutex_);
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        return lease;
    }
    auto& e = it->second;
    std::vector<uint16_t> ids;
    ids.reserve(e.version.tables.size());
    for (const auto& t : e.version.tables) {
        ids.push_back(t.id);
    }
    auto now = planVersion(txn, ids);
    now.functions = lease.version.functions;
    if (!e.version.admits(now)) {
        // DDL, a replaced function, or rows changed (and with them the statistics): bound and planned again.
        e.bound.reset();
        e.plan.reset();
        return lease;
    }
    if (!e.info.reason.empty()) {
        if (!estimatesHold(e.reasonEstimates, parameters, batch)) {
            // KERN-O6: the reason belongs to the plan of another estimate class; this one may be kept.
            e.info.reason.clear();
            e.reasonEstimates.clear();
            e.info.replans++;
            return lease;
        }
        lease.reason = e.info.reason;
        return lease;
    }
    if (!e.plan) {
        return lease; // another execution runs it: this one binds and plans its own
    }
    if (!estimatesHold(e.plan->parameterEstimates, parameters, batch)) {
        // KERN-O6: chosen for estimates these values would change (an index for a few rows, a scan for many).
        e.bound.reset();
        e.plan.reset();
        e.info.replans++;
        return lease;
    }
    // The bound statement goes with the plan: one execution at a time uses either.
    lease.bound = std::move(e.bound);
    lease.plan = std::move(e.plan);
    lease.version = e.version;
    lease.record = false;
    recent_.splice(recent_.begin(), recent_, e.position);
    return lease;
}

void PlanCache::give(Lease lease, const storage::Transaction& txn, size_t capacity) {
    if (capacity == 0) {
        return;
    }
    if (lease.reason.empty() && lease.plan) {
        lease.reason = notReusable(*lease.plan->root);
        if (lease.reason.empty() && lease.plan->readsParameterValues) {
            lease.reason = "the plan holds a parameter's value (a LIMIT per key)";
        }
    }
    Version version = lease.version;
    if (lease.planned) {
        // The tables this execution's planning and running read (recording has stopped), at its snapshot;
        // the catalog and functions as they were when it was bound.
        std::vector<uint16_t> ids;
        if (lease.record) {
            ids = txn.recordedReads();
        }
        version = planVersion(txn, ids);
        version.catalog = lease.version.catalog;
        version.functions = lease.version.functions;
    }
    std::lock_guard lock(mutex_);
    auto [it, added] = entries_.try_emplace(lease.key);
    auto& e = it->second;
    if (added) {
        recent_.push_front(lease.key);
        e.position = recent_.begin();
        e.info.query = lease.query;
    } else {
        recent_.splice(recent_.begin(), recent_, e.position);
    }
    (lease.planned ? e.info.plans : e.info.hits)++;
    e.info.reason = lease.reason;
    e.reasonEstimates.clear();
    if (!e.info.reason.empty()) {
        if (lease.plan) {
            e.reasonEstimates = lease.plan->parameterEstimates;
        }
        e.bound.reset();
        e.plan.reset();
        e.version = version;
    } else if ((!(e.version == version) || !e.plan) && lease.bound && lease.plan) {
        // A concurrent execution may have put a plan back first: keep one.
        e.bound = std::move(lease.bound);
        e.plan = std::move(lease.plan);
        e.version = version;
    }
    e.info.cached = e.plan != nullptr;
    while (entries_.size() > capacity) {
        entries_.erase(recent_.back());
        recent_.pop_back();
    }
}

void PlanCache::clear() {
    std::lock_guard lock(mutex_);
    entries_.clear();
    recent_.clear();
    unbatchable_.clear();
}

void PlanCache::markUnbatchable(const std::string& key, std::pair<uint64_t, uint64_t> version, std::string why) {
    std::lock_guard lock(mutex_);
    if (unbatchable_.size() >= UNBATCHABLE_KEYS && !unbatchable_.count(key)) {
        unbatchable_.clear();
    }
    unbatchable_[key] = {version, std::move(why)};
}

std::optional<std::string> PlanCache::unbatchable(const std::string& key, std::pair<uint64_t, uint64_t> version) const {
    std::lock_guard lock(mutex_);
    auto it = unbatchable_.find(key);
    if (it == unbatchable_.end() || it->second.first != version) {
        return std::nullopt;
    }
    return it->second.second;
}

std::vector<PlanCache::Info> PlanCache::entries() const {
    std::lock_guard lock(mutex_);
    std::vector<Info> out;
    for (const auto& key : recent_) {
        auto info = entries_.at(key).info;
        info.cached = entries_.at(key).plan != nullptr;
        out.push_back(std::move(info));
    }
    return out;
}

PlanCache::Version planVersion(const storage::Transaction& txn, const std::vector<uint16_t>& tables) {
    auto v = takenVersion(txn);
    v.tables.reserve(tables.size());
    for (auto id : tables) {
        PlanCache::TableVersion t;
        t.id = id;
        if (auto state = txn.planState(id)) { // CW6: merges of CPU writes keep the data version
            t.data = state->version;
            t.rows = state->rows;
        } // a table without data: stays so until it gets some
        v.tables.push_back(t);
    }
    return v;
}

// Operators whose open() resets everything an execution changes, that read their data through the
// execution's ExecContext (never the plan-time reader), and whose expressions give the same value
// whenever they run. Anything else keeps the plan from being reused; add an operator here only after
// checking those three things.
std::string notReusable(const processor::PhysicalOperator& op) {
    using namespace processor;
    bool ok = false;
    if (dynamic_cast<const SharedScan*>(&op)) {
        // Materialized once per execution; resetForReuse forgets the last one. Its source is checked with
        // the first scan, which prints it.
        if (auto* source = op.printedSubplan()) {
            if (auto why = notReusable(*source); !why.empty()) {
                return why;
            }
        }
        ok = true;
    } else if (op.printedSubplan()) {
        ok = false;
    } else if (const auto* unwind = dynamic_cast<const Unwind*>(&op)) {
        ok = unwind->list()->stable();
    } else if (const auto* scan = dynamic_cast<const ScanTable*>(&op)) {
        ok = scan->cloneable();
    } else if (const auto* filter = dynamic_cast<const Filter*>(&op)) {
        ok = filter->cloneable();
    } else if (const auto* projection = dynamic_cast<const Projection*>(&op)) {
        ok = projection->cloneable();
    } else if (const auto* extend = dynamic_cast<const Extend*>(&op)) {
        ok = !extend->adjacency().empty(); // topologies fetched when it opens
    } else if (const auto* lookup = dynamic_cast<const PrimaryKeyLookup*>(&op)) {
        ok = lookup->key()->stable();
    } else if (const auto* source = dynamic_cast<const TableSource*>(&op)) {
        // KERN-O3: the batch's parameter table comes from the execution (ExecContext::parameterTable);
        // other tables (rows around a CALL) belong to the execution that planned.
        ok = source->readsParameterTable();
    } else if (const auto* index = dynamic_cast<const IndexLookup*>(&op)) {
        // KERN-O4: no member changes while it runs; keys and bounds are evaluated per chunk with the
        // execution's parameters; the index is read through ExecContext::reader.
        ok = index->expressionsStable();
    } else if (const auto* recursive = dynamic_cast<const RecursiveExtend*>(&op)) {
        // KERN-O4: var-length and shortest paths; see RecursiveExtend::reusable. Hop plans are children.
        ok = recursive->reusable();
    } else if (const auto* valid = dynamic_cast<const temporal::ValidTimeExtend*>(&op)) {
        // KERN-O4: a new State per open (topologies and valid times from the reader, the time argument
        // evaluated with this execution's parameters).
        ok = valid->cloneable();
    } else if (dynamic_cast<const temporal::TemporalExtend*>(&op)) {
        // KERN-O4: open() resets done_; the spec is constant; tables, times and per-row parameters are
        // read when it runs (the parameters are columns its child computes).
        ok = true;
    } else {
        ok = dynamic_cast<const GatherProperties*>(&op) || dynamic_cast<const Flatten*>(&op) ||
             dynamic_cast<const HashAggregate*>(&op) || dynamic_cast<const OrderBy*>(&op) ||
             dynamic_cast<const Limit*>(&op) || dynamic_cast<const Distinct*>(&op) ||
             dynamic_cast<const UnionAll*>(&op) || dynamic_cast<const HashJoin*>(&op) ||
             dynamic_cast<const CrossProduct*>(&op) || dynamic_cast<const SingleRowSource*>(&op) ||
             dynamic_cast<const EmptySource*>(&op) || dynamic_cast<const Intersect*>(&op) ||
             dynamic_cast<const SemiMasker*>(&op);
    }
    if (!ok) {
        return "operator " + op.name() + " is not kept for another execution";
    }
    for (size_t i = 0; i < op.numChildren(); i++) {
        if (auto why = notReusable(op.child(i)); !why.empty()) {
            return why;
        }
    }
    return {};
}

static void releaseMasks(processor::PhysicalOperator& op) {
    if (auto* masker = dynamic_cast<processor::SemiMasker*>(&op)) {
        masker->mask()->reset();
    }
    if (auto* sub = op.printedSubplan()) {
        releaseMasks(*sub);
    }
    for (size_t i = 0; i < op.numChildren(); i++) {
        releaseMasks(op.child(i));
    }
}

void releaseAfterRun(processor::PhysicalOperator& root) {
    releaseMasks(root);
    root.resetForReuse();
}

namespace {

const bool registered = [] {
    using processor::BoundTableFunction;
    using processor::Schema;
    using processor::TableFunction;
    using processor::TableFunctionContext;
    processor::registerTableFunction(TableFunction{"SHOW_PLAN_CACHE", 0, 0,
        [](const std::vector<Value>&, const TableFunctionContext& ctx) {
            Schema s;
            s.add("query", TypeID::STRING);
            s.add("hits", TypeID::INT64);
            s.add("plans", TypeID::INT64);
            s.add("cached", TypeID::BOOL);
            s.add("reason", TypeID::STRING);
            s.add("replans", TypeID::INT64);
            std::vector<std::vector<Value>> rows;
            if (ctx.database) {
                for (const auto& e : ctx.database->get<PlanCache>("plan_cache")->entries()) {
                    rows.push_back({Value(e.query), Value(static_cast<int64_t>(e.hits)),
                        Value(static_cast<int64_t>(e.plans)), Value(e.cached),
                        e.reason.empty() ? Value::null(TypeID::STRING) : Value(e.reason),
                        Value(static_cast<int64_t>(e.replans))});
                }
            }
            return processor::constantTableFunction("SHOW_PLAN_CACHE", std::move(s), std::move(rows));
        }});
    processor::registerTableFunction(TableFunction{"CLEAR_PLAN_CACHE", 0, 0,
        [](const std::vector<Value>&, const TableFunctionContext& ctx) {
            BoundTableFunction f;
            f.name = "CLEAR_PLAN_CACHE";
            f.estimatedRows = 0;
            auto* database = ctx.database;
            f.produce = [database](processor::ExecContext&) {
                if (database) {
                    database->get<PlanCache>("plan_cache")->clear();
                }
                return Chunk{std::make_unique<cudf::table>(), {}, {}};
            };
            return f;
        }});
    return true;
}();

} // namespace

} // namespace creekdb::main
