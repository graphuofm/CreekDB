#pragma once

// Recursive extend (OP-20a..g): variable-length paths with WALK / TRAIL / ACYCLIC semantics,
// SHORTEST, ALL SHORTEST, WSHORTEST, ALL WSHORTEST, recursive node / rel filters, and path
// materialization, for many source rows at once.
//
// Semantics (Cypher, agreeing with Kuzu 0.11.3 where Kuzu is consistent):
//   * Paths start at the source row's node and follow `direction`; BOTH follows every edge from
//     either end, so an undirected self-loop is two different steps (as in Kuzu).
//   * Lengths are numbers of edges; only paths with lowerBound <= length <= upperBound are
//     produced. Length 0 (lowerBound = 0) is the source itself with an empty path.
//   * WALK: anything goes. TRAIL: no edge twice. ACYCLIC: no node twice, except that the last
//     node may be the first one (a path may close a cycle back to its source, then it stops).
//     (Kuzu 0.11.3's ACYCLIC also returns paths that repeat intermediate nodes; we do not.)
//   * nodeMask filters intermediate nodes (not the source, not the destination): a path may end
//     at a node that fails it but not go through one (CY-07 `(r, n | WHERE ...)` on n).
//     edgeMask filters every edge (on r).
//   * SHORTEST: one shortest path per (source row, destination), destination != source unless
//     lowerBound = 0 (which one is unspecified: the dense visited bitmap lets the first of
//     several equal candidates win). ALL SHORTEST: every shortest path.
//   * WSHORTEST(w): one path of minimum total weight among the paths with at most upperBound
//     edges; ALL WSHORTEST: every such path (ties by exact double equality). As with SHORTEST
//     the source is not a destination (unless lowerBound = 0) and minimum paths do not pass
//     through it again (zero-weight cycles elsewhere do produce longer tied paths, up to
//     upperBound). Weights must be non-negative (RuntimeException otherwise); lowerBound must be
//     0 or 1.
//
// Output, one row per (source row, destination, length[, path]) in a cuDF table:
//   0 source       INT32   index of the input row
//   1 destination  INT64   vertex (graph-local number, or INTERNAL_ID with RecursiveIds)
//   2 length       INT64   number of edges
//   3 multiplicity INT64   number of paths this row stands for (see trackPaths)
//   4 cost         FLOAT64 total weight (weighted modes only)
//   then, with trackPaths:
//     nodes        LIST<INT64>  the intermediate nodes in order (Kuzu's NODES(e) of a
//                               recursive rel; the full path adds source and destination)
//     edges        LIST<INT64>  the edges in order (edge ids, or INTERNAL_IDs)
//     forward      LIST<BOOL8>  per edge, whether it was followed from its FROM end
// Without trackPaths, rows are aggregated: WALK, ALL SHORTEST and ALL WSHORTEST give one row per
// (source row, destination, length) with the number of such paths (the query engine repeats rows
// with cudf::repeat or folds the count into aggregates); TRAIL / ACYCLIC rows each stand for one
// path; SHORTEST / WSHORTEST rows for one. With trackPaths every row is one path (multiplicity
// 1). Rows are grouped by source row in input order.
//
// Batching: identical source vertices in different rows (e.g. queries q of one batch) are
// computed once and fanned out. Unique sources are processed in groups (SHORTEST: a visited
// bitmap of groupSize * numVertices bits within 1/16 of the memory limit), and every level is
// expanded in pieces of at most memoryLimit / 96 candidate edges, so working memory stays
// bounded; the result itself is materialized (at most 2^31 - 1 rows per call: feed bounded
// batches of rows).
//
// KERN-E10, output bound: TRAIL / ACYCLIC keep one record per partial path, and a WALK with paths
// materializes every path. Both are capped by pathBudget() (records, materialized paths); past it
// the call throws PathBudgetExceeded instead of growing into pinned host memory. The caller may
// retry with fewer source rows or a firstHopMask (RecursiveExtend does both). With
// RecursiveOptions::pathLimit (ALL_PATHS) the search stops as soon as that many result paths are
// known: per unique source its rows are then the first rows of the unlimited result, in its order
// (by length, then discovery order), holding at least pathLimit paths (fewer only if there are
// no more).

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <rmm/device_uvector.hpp>

#include "creekdb/exception.h"
#include "graph/csr.h"

namespace creekdb::graph {

// The partial paths (TRAIL / ACYCLIC records) or materialized paths (WALK) of one call would pass
// pathBudget(). A RuntimeException with a message for the user; callers that can split the work
// catch it.
class PathBudgetExceeded : public RuntimeException {
public:
    explicit PathBudgetExceeded(const std::string& message) : RuntimeException(message) {}
};

// Records / materialized paths one recursiveExtend call may hold: the device memory limit / 256
// (about 4 million for 1 GiB). GG_RECURSIVE_PATH_BUDGET overrides it (tests).
int64_t pathBudget();

enum class PathSemantic : uint8_t { WALK = 0, TRAIL = 1, ACYCLIC = 2 };

enum class RecursiveMode : uint8_t {
    ALL_PATHS = 0,             // variable length (OP-20a WALK, OP-20b TRAIL / ACYCLIC)
    SHORTEST = 1,              // OP-20c
    ALL_SHORTEST = 2,          // OP-20d
    WEIGHTED_SHORTEST = 3,     // OP-20e
    ALL_WEIGHTED_SHORTEST = 4, // OP-20e
};

// Graph-local numbers <-> INTERNAL_IDs. Local numbers [bases[i], bases[i+1]) belong to table
// tables[i] (offsets 0, 1, ... in that table). A single table t with n rows is {{t}, {0, n}}.
struct IdSpace {
    std::vector<uint32_t> tables;
    std::vector<int64_t> bases; // tables.size() + 1 entries, non-decreasing, bases[0] = 0

    static IdSpace single(uint32_t table, int64_t count) { return {{table}, {0, count}}; }
};

// KERN-O17: a node or rel mask computed on demand. values holds one byte per id: 0 fails, 1 passes,
// kMaskUnknown not computed yet. Before a level (or a piece of one) reads the mask, the engine calls
// fill with the ids it is about to test (INT64, valid, possibly repeated or known already); fill
// must write 0 or 1 for each (writeMaskAt). When they are a quarter of the ids or more it asks for
// every id once instead and marks the mask complete. The matching MaskView of RecursiveGraph
// (nodeMask / edgeMask) views the same bytes.
struct LazyMask {
    static constexpr uint8_t kMaskUnknown = 2;
    uint8_t* values = nullptr;
    int64_t size = 0;
    std::function<void(cudf::column_view ids)> fill;
    mutable bool complete = false; // every id known (set by the engine)
    bool active() const { return values != nullptr; }
};
// The ids (INT64, no nulls) in [begin, end), and the same minus begin.
std::pair<std::unique_ptr<cudf::column>, std::unique_ptr<cudf::column>> idsInRange(cudf::column_view ids, int64_t begin,
    int64_t end);
// values[ids[i]] = passes[i] (BOOL8; NULL counts as false), on the device.
void writeMaskAt(uint8_t* values, cudf::column_view ids, cudf::column_view passes);
// A byte array of `size` unknown entries for a LazyMask (device memory).
std::shared_ptr<rmm::device_uvector<uint8_t>> unknownMask(int64_t size);

// The graph a recursive pattern walks: one vertex set [0, numVertices), its CSR and CSC (for a
// single rel table between one node table: the rel table's Topology; for several tables: a
// unified topology, see buildUnifiedTopology).
struct RecursiveGraph {
    CsrView forward;
    CsrView backward;
    // Indexed by vertex: intermediate nodes must pass (recursive node predicate).
    MaskView nodeMask;
    // Indexed by the CSR's edge ids: every edge must pass (recursive rel predicate).
    MaskView edgeMask;
    // KERN-O17: when set, nodeMask / edgeMask are computed on demand (see LazyMask). A lazy edge mask
    // is the same both ways (no edgeMaskBackward).
    LazyMask lazyNodes;
    LazyMask lazyEdges;
    // Direction::BOTH, when it depends on the way an edge is taken: this one for edges of the backward CSR.
    MaskView edgeMaskBackward;
    // Weighted modes: weight per edge id, numEdgeIds of them.
    const double* weights = nullptr;
    int64_t numEdgeIds = 0;
};

struct RecursiveOptions {
    RecursiveMode mode = RecursiveMode::ALL_PATHS;
    PathSemantic semantic = PathSemantic::WALK; // ALL_PATHS only
    Direction direction = Direction::FORWARD;
    int64_t lowerBound = 1;
    int64_t upperBound = 30;
    bool trackPaths = false;
    // Only destinations passing are produced (indexed by vertex); traversal is unaffected.
    MaskView targetMask;
    // sparse_frontier_threshold (CFG-10): graphs with fewer vertices keep their per-(source, vertex)
    // state in hash tables; from this many on, in dense arrays when they fit in memory.
    int64_t denseFromVertices = 0;
    // Set to whether dense arrays were used (for PROFILE).
    bool* usedDense = nullptr;
    // Out: every multiplicity of the result is 1, known without looking at them.
    bool* unitMultiplicity = nullptr;
    // Out: the candidate edges the search looked at, over all levels and passes: how much work the
    // call did (tests of the early stop with targets read it).
    int64_t* candidateEdges = nullptr;
    // ALL_PATHS: the first hop only goes to vertices passing. Disjoint masks split a source's paths
    // into classes that can be computed one at a time when all of them do not fit in memory.
    MaskView firstHopMask;
    // EE-34: which of several equal shortest paths wins does not depend on races between threads.
    bool deterministic = false;
    // KERN-E10, ALL_PATHS: only this many result paths (counting multiplicities) are needed (-1:
    // all). The search stops once they are known; see the header comment for which rows come out.
    int64_t pathLimit = -1;
    // KERN-E10: the cap on partial / materialized paths of this call: 0 = pathBudget(), -1 = none (the
    // records may then overflow into pinned host memory, up to the host limit).
    int64_t pathBudget = 0;
    // EE-31: called before every level; may throw to stop the computation.
    std::function<void()> checkInterrupt;
};

// Optional ID translation: sources come in as INTERNAL_IDs of `vertices` (rows whose table is
// not in it produce nothing) and destinations / nodes / edges go out as INTERNAL_IDs.
struct RecursiveIds {
    IdSpace vertices;
    IdSpace edges;
};

// sources: INT64 vertices (graph-local numbers, or INTERNAL_IDs with ids); null rows and rows
// outside the graph produce nothing.
// targets (optional, one per source row, the same kind of value): the row produces only its paths
// that end at its target; a row whose target is null or outside the graph produces nothing. The
// result is what the call without targets gives, with the rows of other destinations left out. A
// source is still computed once however many rows (and targets) share it, and the search for a
// source stops as soon as the answers for all of its targets are final: SHORTEST / ALL SHORTEST
// after the level that reaches the last of them, the weighted modes when nothing left to extend
// is cheaper than the dearest of them (see runWeighted).
std::unique_ptr<cudf::table> recursiveExtend(const RecursiveGraph& graph,
    cudf::column_view sources, const RecursiveOptions& options,
    const std::optional<RecursiveIds>& ids = std::nullopt, const cudf::column_view* targets = nullptr);

// Column positions of recursiveExtend's output.
struct RecursiveColumns {
    static constexpr int SOURCE = 0;
    static constexpr int DESTINATION = 1;
    static constexpr int LENGTH = 2;
    static constexpr int MULTIPLICITY = 3;
    // Weighted modes add COST at 4 and shift the path columns by one.
    static constexpr int COST = 4;
    static int nodes(RecursiveMode m) { return isWeighted(m) ? 5 : 4; }
    static int edges(RecursiveMode m) { return nodes(m) + 1; }
    static int forward(RecursiveMode m) { return nodes(m) + 2; }
    static bool isWeighted(RecursiveMode m) {
        return m == RecursiveMode::WEIGHTED_SHORTEST || m == RecursiveMode::ALL_WEIGHTED_SHORTEST;
    }
};

// INTERNAL_ID <-> local number translation on the GPU. toLocal: rows whose table is not in the
// space become null. toInternal: rows outside [0, bases.back()) become null.
std::unique_ptr<cudf::column> toLocalIds(cudf::column_view internalIds, const IdSpace& space);
std::unique_ptr<cudf::column> toInternalIds(cudf::column_view localIds, const IdSpace& space);

// A part of a unified graph: one rel table's topology placed in the unified vertex and edge
// numbering. Vertex v of the FROM table becomes fromBase + v, of the TO table toBase + v; edge
// id e becomes edgeBase + e.
struct TopologyPart {
    const Topology* topology;
    int64_t fromBase;
    int64_t toBase;
    int64_t edgeBase;
};

// CSR + CSC over numVertices unified vertices from several rel tables (multi-label recursive
// patterns, projected graphs). Edge ids of the result are the unified edge numbers.
Topology buildUnifiedTopology(const std::vector<TopologyPart>& parts, int64_t numVertices);

// KERN-O17: buildUnifiedTopology, kept with the first part's topology for as long as that one lives
// (a table version's cached topology, fix-csr): asked again with the same topology objects at the
// same bases it gives the same object. owners[i] owns parts[i].topology.
std::shared_ptr<const Topology> unifiedTopology(const std::vector<std::shared_ptr<const Topology>>& owners,
    const std::vector<TopologyPart>& parts, int64_t numVertices);
// KERN-E10: rows of a counted result (multiplicity per row, in output order) past the first `limit`
// paths are never read: multiplicities are clamped so that their running sum stops at `limit`.
// Returns (rows that keep a path, paths kept); those rows are a prefix.
std::pair<int64_t, int64_t> clampMultiplicities(cudf::mutable_column_view multiplicity, int64_t limit);
// unifiedTopology calls that had to build (tests).
int64_t unifiedTopologyBuilds();

} // namespace creekdb::graph
