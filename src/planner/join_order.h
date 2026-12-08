#pragma once

// PL-10, PL-12, PL-66: join enumeration by dynamic programming over the connected subsets of a
// pattern's rels, with a table of subplans (bushy: two subplans that share a node join on it). The
// enumerator minimizes the logical cost (rows, PL-12) and returns its best plans; the GPU cost
// (PL-61) picks among them. A graph without rels but with property equalities is enumerated the same
// way over subsets of its nodes: two subplans join when an equality connects them.

#include <cstddef>
#include <vector>

namespace creekdb::planner {

struct JoinNodeInfo {
    double rows = 0;           // rows of the node's tables
    double selectivity = 1;    // of the predicates that read only this node
    bool bound = false;        // the input already binds it
    bool indexLookup = false;  // a constant primary key: one row, no scan
    double width = 8;          // bytes per row of the columns its own predicates read
    // PL-62: bytes of those columns not in GPU memory, and the table's segments (a gather of few
    // rows only touches some of them).
    double coldBytes = 0;
    double segments = 1;
    bool hasPredicate = false;
};

struct JoinRelInfo {
    int left = -1, right = -1;
    double degreeFromLeft = 0;  // rows per row of the left node when extending from it
    double degreeFromRight = 0;
    double selectivity = 1;     // of the predicates that read only this rel
    double width = 0;           // bytes per row of those predicates' columns
    // OP-09: closing a cycle on this rel intersects adjacency lists: it costs what comes out, not
    // every neighbor of every row.
    bool intersect = false;
    // Extended from its left node only: a temporal path goes forward in time from where it starts, so
    // walking it from the other end answers a different question.
    bool oneWay = false;
};

// Equality predicates between two nodes, or two subplans given as nodes: at most one per pair.
struct JoinEqualityInfo {
    int left = -1, right = -1;
    double selectivity = 1;     // of all the equalities between the two, per pair of rows
    // The equality reads this side's primary key: the node can be reached by an index lookup.
    bool leftIsKey = false, rightIsKey = false;
};

struct JoinGraph {
    std::vector<JoinNodeInfo> nodes;
    std::vector<JoinRelInfo> rels;
    // Used when there are no rels. A `bound` node then stands for a subplan that already exists.
    std::vector<JoinEqualityInfo> equalities;
    double inputRows = -1;      // >= 0: a plan must start from the input
};

struct JoinStep {
    enum class Kind { INPUT, SCAN, EXTEND, HASH_JOIN, LOOKUP } kind = Kind::SCAN;
    int node = -1;              // SCAN, LOOKUP
    int rel = -1;               // EXTEND
    bool fromLeft = true;       // EXTEND
    // Children: EXTEND and LOOKUP have left, HASH_JOIN has both (right builds).
    int left = -1, right = -1;
    double rows = 0;            // output rows
    double cost = 0;            // logical cost so far (PL-12)
};

struct JoinPlan {
    std::vector<JoinStep> steps;
    int root = -1;
    double cost = 0;
    double gpuMs = 0;
};

// Rows of the operators of the logical plan, in rows: scans what they output, extends what they
// produce before filtering, hash joins twice their build side plus their probe side and output.
double scanLogicalCost(const JoinNodeInfo& node);
double extendLogicalCost(double outputBeforeFilter);
double hashJoinLogicalCost(double probeRows, double buildRows, double outputRows);
// Every input row searches the index, then what is left of them.
double lookupLogicalCost(double inputRows, double outputRows);

// The enumerator's best complete plans, cheapest first (at most maxPlans), each with its gpuMs
// filled by joinGpuMs. Empty when the graph has more than MAX_DP_RELS rels (without rels: nodes) or
// is not connected.
inline constexpr size_t MAX_DP_RELS = 12;
std::vector<JoinPlan> enumerateJoinPlans(const JoinGraph& graph, size_t maxPlans);

// PL-61 / PL-66: predicted time of a plan on the GPU (bytes moved, kernels, cold bytes loaded).
double joinGpuMs(const JoinGraph& graph, const JoinPlan& plan);

} // namespace creekdb::planner
