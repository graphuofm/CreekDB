#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cudf/table/table_view.hpp>

#include "creekdb/creekdb.h"

// Streaming writes and continuous queries (guide/10 §9 TC, TU-09). Open a stream from a Connection;
// the Connection must outlive it. A stream is not thread safe: one thread appends.
namespace creekdb {

namespace main {
class EventStreamImpl;
class ChangeSubscriptionImpl;
} // namespace main

// What happens to an event older than the watermark (TC-04).
enum class LateEventPolicy : uint8_t {
    REJECT,  // dropped and counted
    CORRECT, // stored like any event; continuous queries emit what it changes
    REPORT,  // not stored: handed to lateHandler
};

struct EventStreamOptions {
    // FROM and TO table of the pair to write, for a rel table with several; empty otherwise.
    std::string fromTable, toTable;
    // TU-09: property holding the event ID. An event whose ID the table already holds, or that repeats
    // one earlier in its batch, is dropped, so retried batches are harmless. Empty: no check.
    std::string eventIdProperty;
    // The watermark is the largest event time seen; an event is late when its time is older than the
    // watermark by more than this (in the unit of the EVENT TIME column: days for DATE, microseconds
    // for TIMESTAMP). Negative: nothing is ever late.
    int64_t allowedLateness = 0;
    LateEventPolicy latePolicy = LateEventPolicy::CORRECT;
    std::function<void(QueryResult& lateEvents)> lateHandler;
    // TC-03: only events of the last `gpuWindow` time units stay in GPU memory; segments entirely older
    // leave it after each append and come back from the host tier or disk when read. 0: no limit.
    int64_t gpuWindow = 0;
    // TC-01: merge each batch into the T-CSR right away, so the next query finds it ready.
    bool maintainTemporalGraph = true;
};

struct AppendResult {
    uint64_t accepted = 0;   // rows written
    uint64_t duplicates = 0; // dropped by event ID
    uint64_t late = 0;       // older than the watermark allowed (whatever the policy did with them)
    int64_t watermark = 0;   // largest event time now, in the unit of the column
};

// What one batch changed in a continuous query's result (TC-02).
struct ContinuousUpdate {
    uint64_t batch = 0;
    bool incremental = false; // computed from the new events, not by running the query again
    std::string plan;         // the incremental plan of the first new-event position (diagnostics)
    std::unique_ptr<QueryResult> added;
    std::unique_ptr<QueryResult> retracted; // null when nothing left the result
};

class EventStream {
public:
    explicit EventStream(std::unique_ptr<main::EventStreamImpl> impl);
    ~EventStream();

    // TC-01: one transaction (WAL, then visible). Columns as COPY takes them: for a rel table FROM key,
    // TO key, then the properties in declaration order; for a node table the properties. Converted to
    // the table's types.
    AppendResult append(const cudf::table_view& events);
    // The same with host rows.
    AppendResult append(const std::vector<std::vector<Value>>& rows);
    int64_t watermark() const;
    uint64_t batches() const;

    // TC-02: `cypher` is a read query; after every batch `callback` gets what the batch added to or
    // removed from its result. Queries of fixed patterns without aggregates are computed from the new
    // events alone, as seeds; any other query (temporal path patterns, aggregates, ORDER BY ...) is
    // run again and compared. The callback runs on the appending thread. Returns a handle for
    // unregister. Existing rows are not delivered.
    uint64_t registerContinuousQuery(const std::string& cypher, std::function<void(ContinuousUpdate&)> callback);
    void unregisterContinuousQuery(uint64_t handle);

private:
    std::unique_ptr<main::EventStreamImpl> impl_;
};

// TC-05: the change stream of a system-versioned table (the rows of TQ-12) as it commits, on the
// committing thread, until destroyed. The rows hold the table's properties, then _CHANGE
// (insert / update / delete), _COMMIT_TS, _ENTITY.
class ChangeSubscription {
public:
    explicit ChangeSubscription(std::unique_ptr<main::ChangeSubscriptionImpl> impl);
    ~ChangeSubscription();

private:
    std::unique_ptr<main::ChangeSubscriptionImpl> impl_;
};

std::unique_ptr<EventStream> openEventStream(Connection& connection, const std::string& table,
    EventStreamOptions options = {});
std::unique_ptr<ChangeSubscription> subscribeChanges(Connection& connection, const std::string& table,
    std::function<void(QueryResult& changes)> callback);

} // namespace creekdb
