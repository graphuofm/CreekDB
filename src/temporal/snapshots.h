#pragma once

// Snapshot sequences of a graph on the GPU (guide/10 TA-06, TL-05, TN-01, TN-07; "time is the batch
// axis"). A graph source is a rel table with VALID TIME (a rel is visible at t iff it and both end
// nodes are, TD-05) or with EVENT TIME / a temporal projection (visible at t iff ts <= t, and within
// `window` when given: t - window < ts). The snapshots of Q times become ONE graph, their disjoint
// union, with vertices (q, v): one call of an algorithm whose answer does not cross components (WCC,
// SCC, k-core) answers all times at once.

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <rmm/device_uvector.hpp>

#include "graph/csr.h"
#include "temporal/projection.h"

namespace creekdb::temporal {

struct SnapshotSource {
    ResolvedProjection projection;
    LogicalType timeType;
    bool windowed = false; // an event-time source with a window
    int32_t numVertices = 0;
    std::vector<int64_t> base;
    // Availability of every rel [start, end) and of every dense vertex (empty for deleted rows).
    rmm::device_uvector<int32_t> src, dst;
    rmm::device_uvector<int64_t> start, end, eid;
    rmm::device_uvector<int64_t> nodeStart, nodeEnd;

    SnapshotSource();
};

// `graph`: a rel table or a temporal projection name (guide/07 CY-T1). Throws BinderException.
ResolvedProjection resolveSnapshotGraph(std::string_view graph, const catalog::Catalog& catalog, std::string_view fn,
    processor::DatabaseState* scope = nullptr);
SnapshotSource loadSnapshotSource(const ResolvedProjection& projection, const processor::GraphReader& reader,
    std::optional<int64_t> window);

// The disjoint union of the snapshots at `times`: union vertex i is (vertexKey[i] / V, vertexKey[i] % V)
// = (q, dense v), keys sorted, edges in union numbers with their query.
struct SnapshotUnion {
    int64_t numQueries = 0;
    int64_t denseVertices = 0; // V
    rmm::device_uvector<int64_t> vertexKey;
    rmm::device_uvector<int64_t> edgeSrc, edgeDst;
    rmm::device_uvector<int32_t> edgeQuery;
    graph::Topology topology;

    SnapshotUnion();
    int64_t numVertices() const { return static_cast<int64_t>(vertexKey.size()); }
    int64_t numEdges() const { return static_cast<int64_t>(edgeSrc.size()); }
};
SnapshotUnion buildSnapshotUnion(const SnapshotSource& source, const std::vector<int64_t>& times);

// TA-06: one row per time: (q INT32, nodes INT64, edges INT64, density DOUBLE = edges / (n (n - 1)),
// avg_degree DOUBLE = edges / n, max_degree INT64 = largest in + out degree, components INT64 = weakly
// connected components).
std::unique_ptr<cudf::table> snapshotEvolution(const SnapshotSource& source, const std::vector<int64_t>& times);

enum class SnapshotAlgorithm : uint8_t { WCC, SCC, KCORE, PAGERANK, LOUVAIN };

struct SnapshotAlgorithmOptions {
    double damping = 0.85;
    int64_t maxIterations = 20;
    double tolerance = 1e-7;
    // WCC, SCC, KCORE: true: from the previous snapshot; false: all on the disjoint union; empty: the
    // union unless it is big and few rels change between times (incrementalPays), or does not fit.
    std::optional<bool> incremental;
    // PAGERANK, LOUVAIN: start from the previous snapshot's answer. Off by default: the result is then
    // close to a plain run but not the same bits (SPEC_DECISIONS A18).
    bool warmStart = false;
    // When given: the snapshot CSRs of TK-07, cached with the table version, when the graph is one rel
    // table with VALID TIME over one node table.
    const processor::GraphReader* reader = nullptr;
};

struct SnapshotRunStats {
    int64_t fullRuns = 0;        // algorithm runs on a whole snapshot (or on the disjoint union)
    int64_t incrementalRuns = 0; // steps from the previous snapshot
    int64_t warmRuns = 0;        // runs started from the previous answer
    int64_t touchedVertices = 0; // vertices of the steps' quotients or re-evaluated
    int64_t iterations = 0;      // PageRank updates of all runs
};

// TN-01: (q INT32, node INT64 = dense vertex, value): WCC, SCC group_id (smallest dense vertex of the
// component), KCORE k_degree (INT64), PAGERANK rank (DOUBLE), LOUVAIN louvain_id (INT64). WCC, SCC and
// KCORE run on the disjoint union (one call), or snapshot by snapshot from the previous one when few
// rels change between times (snapshot_series.cu), with the same rows. PAGERANK and LOUVAIN once per time,
// reusing the previous answer when no rel or node became visible or invisible between two neighbouring
// times (sorted by time), started from the previous answer with warmStart. Each time's answer equals the
// algorithm run on that snapshot alone (with warmStart: within what the options allow, A18).
std::unique_ptr<cudf::table> snapshotAlgorithm(const SnapshotSource& source, const std::vector<int64_t>& times,
    SnapshotAlgorithm algorithm, const SnapshotAlgorithmOptions& options = {}, SnapshotRunStats* stats = nullptr);

// snapshot_series.cu: the parts of snapshotAlgorithm that work from one snapshot to the next.
bool incrementalPays(const SnapshotSource& source, const std::vector<int64_t>& times, SnapshotAlgorithm algorithm);
std::unique_ptr<cudf::table> incrementalSnapshots(const SnapshotSource& source, const std::vector<int64_t>& times, SnapshotAlgorithm algorithm,
    const SnapshotAlgorithmOptions& options, SnapshotRunStats* stats);
std::unique_ptr<cudf::table> perSnapshotRuns(const SnapshotSource& source, const std::vector<int64_t>& times, SnapshotAlgorithm algorithm,
    const SnapshotAlgorithmOptions& options, SnapshotRunStats* stats);
// No vertex became visible or invisible in (from, to].
bool nodesUnchanged(const SnapshotSource& source, int64_t from, int64_t to);

// TN-07: (q INT64 = the later time, event STRING = BIRTH | DEATH | CONTINUE | MERGE | SPLIT, community
// INT64, size INT64, related LIST<INT64>) from the Louvain communities of neighbouring times (q >= 1).
// Communities match when they share at least threshold x the smaller one's vertices. A community of
// time q with no match is a BIRTH, of q - 1 a DEATH; two or more matches of a community of q - 1 are
// a SPLIT (community of q - 1, related = those of q), of a community of q a MERGE (community of q,
// related = those of q - 1); a one-to-one match is a CONTINUE (community of q, related = that of q - 1).
// Communities are found on the GPU; the matches are classified on the host (few rows, ledger entry).
std::unique_ptr<cudf::table> communityEvolution(const SnapshotSource& source, const std::vector<int64_t>& times,
    double threshold);

} // namespace creekdb::temporal
