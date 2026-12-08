// Streaming writes, continuous queries, change subscriptions (guide/10 §9 TC, TU-09).
#include "creekdb/temporal_stream.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <mutex>

#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include "binder/binder.h"
#include "common/gpu.h"
#include "common/issue_ledger.h"
#include "expression/expr.h"
#include "extension/attach.h"
#include "main/connection_impl.h"
#include "main/constraint_check.h"
#include "main/database_impl.h"
#include "main/query_result_impl.h"
#include "parser/parser.h"
#include "processor/chunk_util.h"
#include "processor/table_function.h"
#include "storage/column_util.h"
#include "storage/file_reader.h"
#include "storage/internal_id.h"
#include "storage/storage_manager.h"
#include "storage/table_data.h"
#include "storage/temporal_store.h"
#include "storage/transaction.h"

namespace creekdb::main {

namespace {

const cudf::data_type BOOL8{cudf::type_id::BOOL8};

rmm::device_async_resource_ref mr() {
    return gpu::memoryResource();
}

std::vector<catalog::property_id_t> copyProperties(const catalog::TableEntry& entry) {
    std::vector<catalog::property_id_t> props;
    for (auto& p : entry.properties) {
        if (!p.serial) {
            props.push_back(p.id);
        }
    }
    return props;
}

int64_t valueBits(const Value& v) {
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
}

} // namespace

class EventStreamImpl {
public:
    EventStreamImpl(ConnectionImpl& connection, const std::string& tableName, EventStreamOptions options)
        : conn_(connection), options_(std::move(options)) {
        auto& storage = conn_.db_.storage();
        auto txn = storage.beginReadOnly();
        const auto& entry = txn->catalog().getTable(tableName);
        table_ = entry.id;
        if (!entry.temporal.hasEventTime()) {
            throw BinderException("An event stream needs a table with EVENT TIME; " + entry.name + " has none.");
        }
        props_ = copyProperties(entry);
        connection_ = table_;
        if (entry.isRel()) {
            if (!options_.fromTable.empty() || !options_.toTable.empty()) {
                const auto* pair = entry.findConnection(txn->catalog().getTable(options_.fromTable).id,
                    txn->catalog().getTable(options_.toTable).id);
                if (!pair) {
                    throw BinderException("Table " + entry.name + " has no connection from " + options_.fromTable +
                                          " to " + options_.toTable + ".");
                }
                connection_ = pair->id;
            } else if (entry.connections.size() != 1) {
                throw BinderException("The table " + entry.name + " has several FROM-TO pairs: say which one to stream into.");
            } else {
                connection_ = entry.connections[0].id;
            }
            auto pair = *entry.findConnection(connection_);
            isRel_ = true;
            types_.push_back(txn->catalog().getTable(pair.src).primaryKeyProperty().type);
            types_.push_back(txn->catalog().getTable(pair.dst).primaryKeyProperty().type);
            sameTable_ = pair.src == pair.dst;
        }
        auto firstProperty = static_cast<int>(types_.size());
        for (size_t i = 0; i < props_.size(); i++) {
            const auto& def = *entry.findProperty(props_[i]);
            types_.push_back(def.type);
            if (def.id == entry.temporal.eventTime) {
                timeColumn_ = firstProperty + static_cast<int>(i);
            }
            if (!options_.eventIdProperty.empty() && catalog::Catalog::namesEqual(def.name, options_.eventIdProperty)) {
                idColumn_ = firstProperty + static_cast<int>(i);
            }
        }
        if (timeColumn_ < 0) {
            throw BinderException("The EVENT TIME column of " + entry.name + " is not among its COPY columns.");
        }
        if (!options_.eventIdProperty.empty() && idColumn_ < 0) {
            throw BinderException(entry.name + " table does not have property " + options_.eventIdProperty + ".");
        }
        // What the table already holds: the watermark and, for idempotence, the event IDs.
        for (uint32_t s = 0; s < txn->numSegments(connection_); s++) {
            auto stats = txn->columnStats(connection_, s, entry.temporal.eventTime);
            if (!stats.max.isNull()) {
                watermark_ = hasWatermark_ ? std::max(watermark_, valueBits(stats.max)) : valueBits(stats.max);
                hasWatermark_ = true;
            }
            if (idColumn_ >= 0) {
                auto rows = txn->readSegment(connection_, s, {props_[static_cast<size_t>(idColumn_ - firstProperty)]});
                remember(rows.table->view().column(0));
            }
        }
        storage.commit(*txn);
    }

    AppendResult append(const cudf::table_view& events) {
        AppendResult result;
        if (events.num_columns() != static_cast<int>(types_.size())) {
            throw CopyException("An event batch has " + std::to_string(types_.size()) + " columns, got " +
                                std::to_string(events.num_columns()) + ".");
        }
        std::vector<std::unique_ptr<cudf::column>> converted;
        std::vector<cudf::column_view> columns;
        for (size_t c = 0; c < types_.size(); c++) {
            converted.push_back(storage::convertColumn(events.column(static_cast<int>(c)), types_[c]));
            columns.push_back(converted.back()->view());
        }
        cudf::table_view rows(columns);
        auto n = rows.num_rows();
        auto keep = storage::boolColumn(true, n);
        // TU-09: an ID seen before, or earlier in this batch.
        if (idColumn_ >= 0 && n > 0) {
            auto ids = rows.column(idColumn_);
            if (ids.null_count() > 0) {
                throw CopyException("An event batch has rows without an event ID.");
            }
            auto position = storage::sequenceColumn(0, n);
            auto firsts = cudf::stable_distinct(cudf::table_view({ids, position->view()}), {0},
                cudf::duplicate_keep_option::KEEP_FIRST, cudf::null_equality::EQUAL, cudf::nan_equality::ALL_EQUAL,
                gpu::stream(), mr());
            auto isFirst = cudf::contains(firsts->view().column(1), position->view(), gpu::stream(), mr());
            keep = std::move(isFirst);
            if (seen_) {
                auto known = cudf::contains(seen_->view(), ids, gpu::stream(), mr());
                auto fresh = cudf::unary_operation(known->view(), cudf::unary_operator::NOT, gpu::stream(), mr());
                keep = cudf::binary_operation(keep->view(), fresh->view(), cudf::binary_operator::LOGICAL_AND, BOOL8,
                    gpu::stream(), mr());
            }
            result.duplicates = static_cast<uint64_t>(n) - countTrue(keep->view());
        }
        auto times = storage::timeAsInt64(rows.column(timeColumn_));
        // TC-04: late against the watermark before this batch.
        if (hasWatermark_ && options_.allowedLateness >= 0 && n > 0) {
            cudf::numeric_scalar<int64_t> limit(watermark_ - options_.allowedLateness, true, gpu::stream(), mr());
            auto lateRaw = cudf::binary_operation(times->view(), limit, cudf::binary_operator::LESS, BOOL8, gpu::stream(), mr());
            cudf::numeric_scalar<bool> no(false, true, gpu::stream(), mr());
            auto lateFilled = cudf::replace_nulls(lateRaw->view(), no, gpu::stream(), mr());
            auto late = cudf::binary_operation(lateFilled->view(), keep->view(), cudf::binary_operator::LOGICAL_AND, BOOL8,
                gpu::stream(), mr());
            result.late = countTrue(late->view());
            if (result.late > 0 && options_.latePolicy != LateEventPolicy::CORRECT) {
                if (options_.latePolicy == LateEventPolicy::REPORT && options_.lateHandler) {
                    auto lateRows = cudf::apply_boolean_mask(rows, late->view(), gpu::stream(), mr());
                    QueryResult report(QueryResultImpl::fromChunk(chunkOf(std::move(lateRows))));
                    options_.lateHandler(report);
                }
                auto notLate = cudf::unary_operation(late->view(), cudf::unary_operator::NOT, gpu::stream(), mr());
                keep = cudf::binary_operation(keep->view(), notLate->view(), cudf::binary_operator::LOGICAL_AND, BOOL8,
                    gpu::stream(), mr());
            }
        }
        auto accepted = cudf::apply_boolean_mask(rows, keep->view(), gpu::stream(), mr());
        result.accepted = static_cast<uint64_t>(accepted->num_rows());
        auto& storage = conn_.db_.storage();
        uint64_t start = 0, end = 0;
        batches_++;
        if (result.accepted > 0) {
            auto txn = storage.beginWrite(std::chrono::milliseconds(30000));
            try {
                // The stream writes through storage::Transaction, which checks nothing itself; a user's
                // UNIQUE / NOT NULL / CHECK constraints apply here exactly as to a statement (I4).
                const auto baseline = constraintBaseline(*txn);
                start = txn->numOffsets(connection_);
                txn->copyFrom(table_, accepted->view(), props_, isRel_ ? connection_ : catalog::INVALID_TABLE_ID);
                end = txn->numOffsets(connection_);
                checkConstraints(*txn, baseline, conn_.bindOptions());
                storage.commit(*txn);
            } catch (...) {
                storage.rollback(*txn);
                throw;
            }
            if (idColumn_ >= 0) {
                remember(accepted->view().column(idColumn_));
            }
            auto acceptedTimes = storage::timeAsInt64(accepted->view().column(timeColumn_));
            auto top = cudf::reduce(acceptedTimes->view(), *cudf::make_max_aggregation<cudf::reduce_aggregation>(),
                cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
            if (top->is_valid(gpu::stream())) {
                auto m = static_cast<cudf::numeric_scalar<int64_t>&>(*top).value(gpu::stream());
                watermark_ = hasWatermark_ ? std::max(watermark_, m) : m;
                hasWatermark_ = true;
            }
            auto read = storage.beginReadOnly();
            if (options_.maintainTemporalGraph && sameTable_) {
                read->temporalGraph(connection_); // the batch moves from the staged rows into the T-CSR
            }
            if (options_.gpuWindow > 0 && hasWatermark_) {
                read->evictEventsOlderThan(connection_, watermark_ - options_.gpuWindow); // TC-03
            }
            storage.commit(*read);
            for (auto& [id, query] : continuous_) {
                runContinuous(query, start, end);
            }
        }
        result.watermark = watermark_;
        return result;
    }

    AppendResult append(const std::vector<std::vector<Value>>& rows) {
        processor::Schema schema;
        for (size_t c = 0; c < types_.size(); c++) {
            schema.add("c" + std::to_string(c), types_[c]);
        }
        auto chunk = processor::chunkFromRows(schema, rows);
        return append(chunk.table->view());
    }

    int64_t watermark() const { return watermark_; }
    uint64_t batches() const { return batches_; }

    uint64_t registerQuery(const std::string& text, std::function<void(ContinuousUpdate&)> callback) {
        Continuous query;
        auto statements = parser::parse(text);
        if (statements.size() != 1 || statements[0]->kind != parser::StatementKind::QUERY) {
            throw BinderException("A continuous query is one read query.");
        }
        query.statement = std::shared_ptr<parser::Statement>(std::move(statements[0]));
        query.callback = std::move(callback);
        auto& storage = conn_.db_.storage();
        auto txn = storage.beginReadOnly();
        extension::UseScope useScope(&conn_.use_); // F-4: names of the connection's attached databases
        binder::Binder binder(txn->catalog(), conn_.bindOptions());
        auto bound = binder.bind(*query.statement);
        const auto* q = dynamic_cast<const binder::BoundQuery*>(bound.get());
        if (!q || !q->readOnly) {
            throw BinderException("A continuous query is one read query.");
        }
        query.deltaRels = deltaRelsOf(*q);
        query.incremental = query.deltaRels > 0;
        if (!query.incremental) {
            // Run again and compare: the current result is what later batches compare with.
            auto first = conn_.runQuery(*q, *txn, {}, nullptr, false, nullptr, nullptr, false);
            query.previous = hostRows(*first);
        }
        storage.commit(*txn);
        auto id = nextQuery_++;
        continuous_.emplace(id, std::move(query));
        return id;
    }

    void unregisterQuery(uint64_t id) { continuous_.erase(id); }

private:
    struct Continuous {
        std::shared_ptr<parser::Statement> statement;
        std::function<void(ContinuousUpdate&)> callback;
        bool incremental = false;
        int deltaRels = 0;
        // Non-incremental queries: the rows of the last result, by their text, with multiplicity.
        std::map<std::string, int64_t> previous;
        uint64_t batch = 0;
    };

    uint64_t countTrue(const cudf::column_view& mask) const {
        auto sum = cudf::reduce(mask, *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
            cudf::data_type{cudf::type_id::INT64}, gpu::stream(), mr());
        return sum->is_valid(gpu::stream())
                   ? static_cast<uint64_t>(static_cast<cudf::numeric_scalar<int64_t>&>(*sum).value(gpu::stream()))
                   : 0;
    }

    Chunk chunkOf(std::unique_ptr<cudf::table> rows) const {
        Chunk chunk;
        chunk.table = std::move(rows);
        chunk.types = types_;
        for (size_t c = 0; c < types_.size(); c++) {
            chunk.names.push_back("c" + std::to_string(c));
        }
        return chunk;
    }

    void remember(const cudf::column_view& ids) {
        if (ids.size() == 0) {
            return;
        }
        if (seen_) {
            seen_ = cudf::concatenate(std::vector<cudf::column_view>{seen_->view(), ids}, gpu::stream(), mr());
        } else {
            seen_ = std::make_unique<cudf::column>(ids, gpu::stream(), mr());
        }
    }

    // The number of rels of the stream's pair in a query the delta rule can answer: one reading of
    // MATCHes only, a plain RETURN. 0 otherwise.
    int deltaRelsOf(const binder::BoundQuery& q) const {
        if (q.singles.size() != 1 || q.singles[0].parts.size() != 1 || !q.subqueries.empty()) {
            return 0;
        }
        const auto& part = q.singles[0].parts[0];
        const auto& p = part.projection;
        if (!part.updates.empty() || p.distinct || p.aggregating || !p.orderBy.empty() || p.skip || p.limit ||
            p.sequenced) {
            return 0;
        }
        int rels = 0;
        for (const auto& reading : part.reading) {
            const auto* match = std::get_if<binder::BoundMatch>(&reading);
            if (!match || match->optional) {
                return 0;
            }
            for (const auto& rel : match->graph.rels) {
                bool hit = std::find(rel->connections.begin(), rel->connections.end(), connection_) != rel->connections.end();
                if (hit && rel->recursive) {
                    return 0;
                }
                rels += hit;
            }
        }
        return rels;
    }

    // Delta rule over the rels r1..rk of the stream: the rows with r_i new, r_1..r_(i-1) old, the
    // rest anything, for each i: every new row exactly once, each found from its new event.
    void runContinuous(Continuous& query, uint64_t start, uint64_t end) {
        auto& storage = conn_.db_.storage();
        auto txn = storage.beginReadOnly();
        ContinuousUpdate update;
        update.batch = ++query.batch;
        update.incremental = query.incremental;
        if (query.incremental) {
            const auto type = LogicalType(TypeID::INTERNAL_ID);
            auto lo = expr::literal(Value::fixed(type, storage::makeInternalId(connection_, start)));
            auto hi = expr::literal(Value::fixed(type, storage::makeInternalId(connection_, end)));
            std::vector<std::unique_ptr<cudf::table>> pieces;
            std::vector<std::string> names;
            std::vector<LogicalType> types;
            for (int i = 0; i < query.deltaRels; i++) {
                extension::UseScope useScope(&conn_.use_); // F-4: names of the connection's attached databases
                binder::Binder binder(txn->catalog(), conn_.bindOptions());
                auto bound = binder.bind(*query.statement);
                auto& q = static_cast<binder::BoundQuery&>(*bound);
                int position = 0;
                for (auto& reading : q.singles[0].parts[0].reading) {
                    auto& match = std::get<binder::BoundMatch>(reading);
                    for (const auto& rel : match.graph.rels) {
                        if (std::find(rel->connections.begin(), rel->connections.end(), connection_) == rel->connections.end()) {
                            continue;
                        }
                        auto id = expr::column(0, type, rel->idColumn());
                        if (position == i) {
                            match.predicates.push_back(expr::comparison(CmpOp::GE, id, lo));
                            match.predicates.push_back(expr::comparison(CmpOp::LT, id, hi));
                        } else if (position < i) {
                            match.predicates.push_back(expr::orOf(expr::comparison(CmpOp::LT, id, lo),
                                expr::comparison(CmpOp::GE, id, hi)));
                        }
                        position++;
                    }
                }
                std::string plan;
                auto result = conn_.runQuery(q, *txn, {}, nullptr, false, i == 0 ? &plan : nullptr, nullptr, false);
                if (i == 0) {
                    update.plan = std::move(plan);
                }
                names = result->names;
                types = result->types;
                pieces.push_back(result->releaseDevice());
            }
            std::vector<cudf::table_view> views;
            int64_t rows = 0;
            for (auto& p : pieces) {
                views.push_back(p->view());
                rows += p->num_rows();
            }
            storage.commit(*txn);
            if (rows == 0) {
                return;
            }
            Chunk chunk;
            chunk.table = views.size() == 1 ? std::move(pieces[0]) : cudf::concatenate(views, gpu::stream(), mr());
            chunk.names = names;
            chunk.types = types;
            auto impl = QueryResultImpl::fromChunk(std::move(chunk));
            impl->displayZone = conn_.sessionZone_;
            update.added = std::make_unique<QueryResult>(std::move(impl));
            query.callback(update);
            return;
        }
        // Run again; what changed comes from comparing the rows on the host.
        extension::UseScope useScope(&conn_.use_); // F-4: names of the connection's attached databases
        binder::Binder binder(txn->catalog(), conn_.bindOptions());
        auto bound = binder.bind(*query.statement);
        auto& q = static_cast<binder::BoundQuery&>(*bound);
        auto result = conn_.runQuery(q, *txn, {}, nullptr, false, nullptr, nullptr, false);
        storage.commit(*txn);
        ledger::cpuFallback("continuous query", "a query the delta rule cannot answer is run again and compared on the host");
        auto rows = hostRows(*result);
        std::vector<std::vector<Value>> added, retracted;
        auto rowValues = [&](uint64_t r) {
            std::vector<Value> values;
            for (size_t c = 0; c < result->names.size(); c++) {
                values.push_back(result->value(r, c));
            }
            return values;
        };
        auto counts = query.previous;
        for (uint64_t r = 0; r < result->numRows(); r++) {
            auto key = rowKey(*result, r);
            auto it = counts.find(key);
            if (it != counts.end() && it->second > 0) {
                it->second--;
            } else {
                added.push_back(rowValues(r));
            }
        }
        for (auto& [key, count] : counts) {
            for (int64_t k = 0; k < count; k++) {
                retracted.push_back(previousRows_[key]);
            }
        }
        for (uint64_t r = 0; r < result->numRows(); r++) {
            previousRows_[rowKey(*result, r)] = rowValues(r);
        }
        query.previous = std::move(rows);
        if (added.empty() && retracted.empty()) {
            return;
        }
        processor::Schema schema;
        for (size_t c = 0; c < result->names.size(); c++) {
            schema.add(result->names[c], result->types[c]);
        }
        auto wrap = [&](const std::vector<std::vector<Value>>& values) {
            auto impl = QueryResultImpl::fromChunk(processor::chunkFromRows(schema, values));
            impl->displayZone = conn_.sessionZone_;
            return std::make_unique<QueryResult>(std::move(impl));
        };
        update.added = wrap(added);
        if (!retracted.empty()) {
            update.retracted = wrap(retracted);
        }
        query.callback(update);
    }

    std::string rowKey(const QueryResultImpl& r, uint64_t row) const {
        std::string key;
        for (size_t c = 0; c < r.names.size(); c++) {
            key += r.value(row, c).toString();
            key += '\x1f';
        }
        return key;
    }

    std::map<std::string, int64_t> hostRows(const QueryResultImpl& r) {
        std::map<std::string, int64_t> rows;
        for (uint64_t i = 0; i < r.numRows(); i++) {
            auto key = rowKey(r, i);
            rows[key]++;
            if (!previousRows_.count(key)) {
                std::vector<Value> values;
                for (size_t c = 0; c < r.names.size(); c++) {
                    values.push_back(r.value(i, c));
                }
                previousRows_[key] = std::move(values);
            }
        }
        return rows;
    }

    ConnectionImpl& conn_;
    EventStreamOptions options_;
    catalog::table_id_t table_ = catalog::INVALID_TABLE_ID;
    catalog::table_id_t connection_ = catalog::INVALID_TABLE_ID;
    bool isRel_ = false;
    bool sameTable_ = false;
    std::vector<catalog::property_id_t> props_;
    std::vector<LogicalType> types_;
    int timeColumn_ = -1;
    int idColumn_ = -1;
    bool hasWatermark_ = false;
    int64_t watermark_ = 0;
    uint64_t batches_ = 0;
    std::unique_ptr<cudf::column> seen_;
    uint64_t nextQuery_ = 1;
    std::map<uint64_t, Continuous> continuous_;
    std::map<std::string, std::vector<Value>> previousRows_; // key -> values, for retractions
};

class ChangeSubscriptionImpl {
public:
    ChangeSubscriptionImpl(ConnectionImpl& connection, const std::string& tableName,
        std::function<void(QueryResult&)> callback)
        : conn_(connection), callback_(std::move(callback)) {
        auto& storage = conn_.db_.storage();
        auto txn = storage.beginReadOnly();
        const auto& entry = txn->catalog().getTable(tableName);
        if (!entry.temporal.systemVersioning) {
            throw BinderException("Changes of " + entry.name + " need WITH SYSTEM VERSIONING.");
        }
        tableName_ = entry.name;
        storage.commit(*txn);
        listener_ = storage.addCommitListener([this](int64_t from, int64_t to) { deliver(from, to); });
    }

    ~ChangeSubscriptionImpl() { conn_.db_.storage().removeCommitListener(listener_); }

private:
    void deliver(int64_t from, int64_t to) {
        auto& storage = conn_.db_.storage();
        auto txn = storage.beginReadOnly();
        const auto* entry = txn->catalog().findTable(tableName_);
        if (!entry || !entry->temporal.systemVersioning) {
            storage.commit(*txn);
            return;
        }
        std::vector<catalog::table_id_t> ids;
        if (entry->isNode()) {
            ids.push_back(entry->id);
        } else {
            for (auto& c : entry->connections) {
                ids.push_back(c.id);
            }
        }
        std::vector<catalog::property_id_t> columns;
        for (auto& p : entry->properties) {
            columns.push_back(p.id);
        }
        for (auto id : ids) {
            auto chunk = txn->changesBetween(id, columns, from, to);
            if (chunk.numRows() > 0) {
                QueryResult result(QueryResultImpl::fromChunk(std::move(chunk)));
                callback_(result);
            }
        }
        storage.commit(*txn);
    }

    ConnectionImpl& conn_;
    std::function<void(QueryResult&)> callback_;
    std::string tableName_;
    uint64_t listener_ = 0;
};

} // namespace creekdb::main

namespace creekdb {

EventStream::EventStream(std::unique_ptr<main::EventStreamImpl> impl) : impl_(std::move(impl)) {}
EventStream::~EventStream() = default;
AppendResult EventStream::append(const cudf::table_view& events) {
    return impl_->append(events);
}
AppendResult EventStream::append(const std::vector<std::vector<Value>>& rows) {
    return impl_->append(rows);
}
int64_t EventStream::watermark() const {
    return impl_->watermark();
}
uint64_t EventStream::batches() const {
    return impl_->batches();
}
uint64_t EventStream::registerContinuousQuery(const std::string& cypher, std::function<void(ContinuousUpdate&)> callback) {
    return impl_->registerQuery(cypher, std::move(callback));
}
void EventStream::unregisterContinuousQuery(uint64_t handle) {
    impl_->unregisterQuery(handle);
}

ChangeSubscription::ChangeSubscription(std::unique_ptr<main::ChangeSubscriptionImpl> impl) : impl_(std::move(impl)) {}
ChangeSubscription::~ChangeSubscription() = default;

std::unique_ptr<EventStream> openEventStream(Connection& connection, const std::string& table, EventStreamOptions options) {
    return std::make_unique<EventStream>(std::make_unique<main::EventStreamImpl>(connection.impl(), table, std::move(options)));
}

std::unique_ptr<ChangeSubscription> subscribeChanges(Connection& connection, const std::string& table,
    std::function<void(QueryResult& changes)> callback) {
    return std::make_unique<ChangeSubscription>(
        std::make_unique<main::ChangeSubscriptionImpl>(connection.impl(), table, std::move(callback)));
}

} // namespace creekdb
