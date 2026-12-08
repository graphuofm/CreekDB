#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "temporal/plan.h"
#include "temporal_graph.h"

namespace creekdb::temporal::reference {

// CPU reference of the frontier algebra (guide/01 §5-§7): interprets a Plan row by row, exactly as
// the operators are defined, with simple loops and std containers. It is the oracle the GPU
// executor is compared with operator by operator, and it executes illegal plans too (the "wrong
// implementation" column of guide/04 §6.3) when asked not to check them.
//
// Row order is part of the contract, so the GPU executor can be compared row by row:
//   seed      one row per query, in q order;
//   expand    input row order, then the candidate edges in (t, eid) order;
//   sample    input row order, then LAST / FIRST / UNIFORM_NR in candidate order, UNIFORM / EXP in
//             draw order j;
//   select    input order;
//   merge     groups in ascending key order (q, v, tau); the representative of a group is chosen by
//             the agg's tie rule (guide/01 §6), remaining ties by input order;
//   fix       the final A (a merge output);
//   layered   F_0, F_1, ..., F_k concatenated.

struct FrontierRow {
    int32_t q = 0;
    int32_t v = 0;
    int64_t tau = 0;
    int32_t hop = 0;
    int64_t e = -1;
    int64_t a = 1;
    int32_t pv = -1;
    int64_t ptau = 0;
    int64_t slot[NUM_SLOTS] = {};

    int64_t get(Col c) const;
    void set(Col c, int64_t value);
};

struct ExecStats {
    // Iterations run by the last fix / layered (layers for layered).
    int32_t iterations = 0;
    // false if a fix / layered stopped at maxIter with rows still to process.
    bool terminated = true;
    // An annotation sum hit INT64_MAX (EC-12).
    bool saturated = false;
    // Per query: the last iteration of the last fix / layered in which it still had rows (TM-10).
    std::vector<int32_t> lastActive;
};

// Segments of a temporal graph in both directions, sorted by (t, eid).
class SegmentIndex {
public:
    explicit SegmentIndex(const TemporalGraph& g);
    const std::vector<TemporalEdge>& segment(int32_t v, PathDirection dir) const {
        return dir == PathDirection::OUT ? out[v] : in[v];
    }
    int32_t numVertices() const { return n; }
    int64_t numEdges() const { return m; }

private:
    int32_t n;
    int64_t m;
    std::vector<std::vector<TemporalEdge>> out, in;
};

std::vector<FrontierRow> seedRows(const SeedTable& seeds);

// Runs plan on seed(seeds). With check = true an illegal plan throws PlannerException.
std::vector<FrontierRow> runReference(const Plan& plan, const SegmentIndex& g,
    const SeedTable& seeds, ExecStats* stats = nullptr, bool check = true);

// Single operators, for operator-level comparisons with the GPU.
std::vector<FrontierRow> referenceExpand(const std::vector<FrontierRow>& in, const ExpandOp& op,
    const SegmentIndex& g, const SeedTable& seeds);
std::vector<FrontierRow> referenceSample(const std::vector<FrontierRow>& in, const SampleOp& op,
    const SegmentIndex& g, const SeedTable& seeds);
std::vector<FrontierRow> referenceSelect(const std::vector<FrontierRow>& in, const SelectOp& op,
    const SeedTable& seeds);
std::vector<FrontierRow> referenceMerge(const std::vector<FrontierRow>& in, const MergeSpec& spec,
    bool* saturated = nullptr);

std::string toString(const FrontierRow& r);

} // namespace creekdb::temporal::reference
