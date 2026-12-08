#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "temporal/time_rule.h"

namespace creekdb::temporal {

// Plans of the frontier algebra (guide/01 §5-§8). A plan is a pipeline of operators applied to
// seed(S); every operator maps a frontier F(q, v, tau, hop, e, a, ...) to a frontier (closure,
// guide/01 §6). The same plan is executed by the CPU reference (test/temporal/reference) and by the
// GPU executor (temporal/frontier_exec.h), and the legality checker (guide/01 §8, guide/04 PL-T)
// works on it. Plans are host-side values.

// Columns of a frontier row. PV / PTAU are the parent row's vertex and time (written by expand and
// sample when keepParent is set); SLOT0..SLOT5 are user columns written by bind (p1..pk, S4).
enum class Col : uint8_t { Q, V, TAU, HOP, E, A, PV, PTAU, SLOT0, SLOT1, SLOT2, SLOT3, SLOT4, SLOT5 };
constexpr int NUM_SLOTS = 6;

// An int64 value a row can see: a constant, a column of the row, or a per-query parameter (a
// column of the seed table looked up by q; "seed_v" and "seed_tau" always exist).
struct Operand {
    enum class Kind : uint8_t { CONST, ROW, QUERY };
    Kind kind = Kind::CONST;
    int64_t value = 0;  // CONST
    Col col = Col::TAU; // ROW
    std::string name;   // QUERY

    static Operand constant(int64_t v) { return Operand{Kind::CONST, v, Col::TAU, {}}; }
    static Operand row(Col c) { return Operand{Kind::ROW, 0, c, {}}; }
    static Operand query(std::string n) { return Operand{Kind::QUERY, 0, Col::TAU, std::move(n)}; }
};

// base [+ plus], saturating at the int64 range (EC-08).
struct Param {
    Operand base;
    std::optional<Operand> plus;

    static Param constant(int64_t v) { return Param{Operand::constant(v), std::nullopt}; }
    static Param query(std::string n) { return Param{Operand::query(std::move(n)), std::nullopt}; }
};

// The time rule of one expand / sample step. param is D (DEADLINE), delta (WAIT) or W
// (BWD_WINDOW); FWD and BWD take none. clip is the bound pushed down by rule L5 / PL-T11: forward
// rules additionally require t <= clip, backward rules t >= clip.
struct Step {
    PathDirection dir = PathDirection::OUT;
    TimeRule rule = TimeRule::FWD;
    bool strict = true;
    std::optional<Param> param;
    std::optional<Param> clip;
};

// costSlot (TP-06): the slot holding the path cost as the bit pattern of a non-negative double;
// each step adds the edge weight to it (non-negative doubles order like their bits).
struct ExpandOp {
    Step step;
    bool keepParent = false;
    std::optional<Col> costSlot;
};

enum class CmpOp : uint8_t { EQ, NE, LT, LE, GT, GE };
struct Cmp {
    Operand lhs;
    CmpOp op;
    Operand rhs;
};
// Keeps rows for which every comparison holds (an empty list keeps everything).
struct SelectOp {
    std::vector<Cmp> all;
};

// Merge keys are a subset of {q, v, tau}. L1 requires q.
enum MergeKey : uint8_t { KEY_Q = 1, KEY_V = 2, KEY_TAU = 4 };
enum class Agg : uint8_t { MIN_T, MAX_T, SUM_A, ANY, COUNT };
struct MergeSpec {
    uint8_t keys = KEY_Q | KEY_V;
    Agg agg = Agg::MIN_T;
};
struct MergeOp {
    MergeSpec spec;
};

enum class Policy : uint8_t { LAST, FIRST, UNIFORM, UNIFORM_NR, EXP };
// k draws per input row; with fanouts, an input row with hop h draws fanouts[h] instead (0 past
// the end), which gives the per-layer fanouts of QY-05 inside one layered loop.
struct SampleOp {
    Step step;
    Policy policy = Policy::LAST;
    int32_t k = 1;
    std::vector<int32_t> fanouts;
    double lambda = 0;                             // EXP
    Operand rngSeed = Operand::query("rng_seed"); // UNIFORM, UNIFORM_NR, EXP
    bool keepParent = true;
    bool closedForm = false; // EXP: O(1) draws on segments of evenly spaced times (TM-15)
};

// slot := column of the row.
struct BindOp {
    Col slot;
    Col src;
};

struct Op;
using Pipeline = std::vector<Op>;

// Semi-naive fixpoint (guide/01 §6).
struct FixOp {
    Pipeline body;
    MergeSpec merge;
    int32_t maxIter = 0; // 0: the number of vertices
};

// Layered iteration: F_i = merge(body(F_{i-1})) for i = 1..k, output F_0 u ... u F_k. k is a
// constant or a per-query parameter; without k the iteration runs until a layer is empty (at most
// maxIter layers; hitting the limit is reported as non-termination).
struct LayeredOp {
    Pipeline body;
    std::optional<MergeSpec> merge;
    std::optional<Operand> k;
    int32_t maxIter = 0; // 0: 4 * number of vertices + 64
};

struct Op {
    std::variant<ExpandOp, SelectOp, MergeOp, SampleOp, BindOp, FixOp, LayeredOp> node;
};

enum class Semiring : uint8_t { BOOL, COUNT };

struct Plan {
    Semiring semiring = Semiring::BOOL;
    Pipeline ops; // applied to seed(S)
};

// ---- Builders -------------------------------------------------------------------------------

inline Op expand(Step s, bool keepParent = false) {
    return Op{ExpandOp{std::move(s), keepParent, std::nullopt}};
}
inline Op select(std::vector<Cmp> all) {
    return Op{SelectOp{std::move(all)}};
}
inline Op merge(uint8_t keys, Agg agg) {
    return Op{MergeOp{MergeSpec{keys, agg}}};
}
inline Op sample(Step s, Policy policy, int32_t k, Operand rngSeed = Operand::query("rng_seed"),
    double lambda = 0) {
    return Op{SampleOp{std::move(s), policy, k, {}, lambda, std::move(rngSeed), true}};
}
inline Op sampleFanouts(Step s, Policy policy, std::vector<int32_t> fanouts,
    Operand rngSeed = Operand::query("rng_seed")) {
    return Op{SampleOp{std::move(s), policy, 0, std::move(fanouts), 0, std::move(rngSeed), true}};
}
inline Op bind(Col slot, Col src) {
    return Op{BindOp{slot, src}};
}
inline Op fix(Pipeline body, MergeSpec m, int32_t maxIter = 0) {
    return Op{FixOp{std::move(body), m, maxIter}};
}
inline Op layered(Pipeline body, std::optional<MergeSpec> m, std::optional<Operand> k,
    int32_t maxIter = 0) {
    return Op{LayeredOp{std::move(body), m, std::move(k), maxIter}};
}
inline Cmp cmp(Operand l, CmpOp op, Operand r) {
    return Cmp{std::move(l), op, std::move(r)};
}

// ---- Legality (guide/01 §8, guide/04 §6.1) --------------------------------------------------

struct Violation {
    std::string rule; // "L1", "L2", "L3", "L4", "L6", "PARAM"
    std::string message;
};

// Names of the per-query parameter columns the seed table provides (besides seed_v, seed_tau).
struct SeedSchema {
    std::vector<std::string> params;
    bool has(const std::string& name) const;
};

// The seed list of one batch, host side (guide/01 §1): query q starts at vertex v[q] at time
// tau[q]; every other per-query parameter (deadline, delta, window, k, rng_seed, ...) is an int64
// column. "seed_v" and "seed_tau" name v and tau.
struct SeedTable {
    std::vector<int32_t> v;
    std::vector<int64_t> tau;
    std::vector<std::string> paramNames;
    std::vector<std::vector<int64_t>> params;

    size_t size() const { return v.size(); }
    // Appends a query; its parameters start at 0.
    void add(int32_t vertex, int64_t time);
    void setParam(const std::string& name, std::vector<int64_t> values);
    void setParamAll(const std::string& name, int64_t value);
    // The column of a parameter ("seed_tau" included, "seed_v" excluded), or nullptr.
    const std::vector<int64_t>* find(const std::string& name) const;
    SeedSchema schema() const;
};

// Checks L1 (merge keys contain q), L2 (merging tau away in the middle of an iteration only for
// monotone rules, MIN_T forward / MAX_T backward), L3 (COUNT iterations merge on keys with tau and
// iterate with layered), L4 (non-strict COUNT needs k), L6 (sample input deduplicated on
// (q, v, tau)) and parameter completeness (PL-T6). Returns every violation found.
std::vector<Violation> checkPlan(const Plan& plan, const SeedSchema& schema);

// Throws PlannerException listing the violations if the plan is illegal.
void requireLegal(const Plan& plan, const SeedSchema& schema);

// PL-T13 (TM-13): may the queries of this plan, one start vertex and one start time per query, run as
// one search whose rows stand for several queries? Empty result: legal; otherwise why not. The plan
// must be QY-07's: fix(expand(theta), merge[(q, v), MIN_T]), filters on the vertex, merge[q, COUNT].
//
// The rows are (v, tau, hi): with the queries by start time, every query of rank <= hi can be at v by
// tau. Why each query gets exactly its own answer:
// 1. Downward closure. theta is FWD or DEADLINE, so a path that a start h can take, a start h' <= h can
//    take too: the admissible edges from tau do not depend on how long ago the path began. So the
//    queries at a state form a prefix of the ranks, and hi says which. (WAIT and BWD_WINDOW bound the
//    first edge from the start: a later start takes edges an earlier one may not. Not legal.)
// 2. Deadlines leave the search (L5 read backwards). Times do not fall along a path, so with deadline D
//    the earliest arrival at v is the unconstrained one when that is <= D and nothing otherwise. Rows
//    expand under the largest deadline of their prefix; each query tests its own at the end.
// 3. Dominance. (v, tau, hi) makes (v, tau', hi') useless when tau <= tau' and hi >= hi': for each rank
//    of the second, the first is at v no later, and by monotony (L2) expands to a superset. Induction
//    on rounds: after round r the rows of v give, for each rank, the earliest arrival with at most r
//    hops, as the plan's merge[(q, v), MIN_T] does for that query alone.
// 4. Merged expansion. Rows of v with tau1 < tau2 have hi1 < hi2 (3), and an edge after tau2 leaves
//    the second with the larger hi, so by 3 the first need not read it. Each row reads up to the next
//    row's tau, which holds across rounds because a row already expanded has already emitted those
//    edges with its hi.
// 5. L1 and L7 stand: no answer mixes queries, as 1-3 give each rank its own arrival times, and no
//    random number is involved. The final count is per query over distinct vertices (L3 does not apply:
//    no path counts are carried). Not legal for hop-bounded plans (layered): a later arrival with
//    fewer hops may be the one that reaches further, so (tau, hi) alone does not dominate; for COUNT
//    (L3) and sampling (the random key contains q).
std::vector<std::string> mergedExpansionLegal(const Plan& plan);
// Throws PlannerException with the reasons when it is not legal.
void requireMergedExpansion(const Plan& plan);

// ---- Rewrites (guide/04 §6.2). Each returns the number of places it changed. ----------------

// PL-T5: inserts merge[(q, v, tau), ANY] before every sample whose input is not deduplicated.
int insertSampleDedupe(Plan& plan);
// PL-T10: fix / layered merging on (q, v, tau) with ANY whose body only has monotone steps of one
// direction merge on (q, v) with MIN_T (forward) or MAX_T (backward) instead. BOOL semiring only.
int earlyMerge(Plan& plan);
// PL-T11: select(tau <= X) right after a forward fix / layered (X a constant or a query parameter)
// is pushed into the clip of every step of the body; backward symmetric with tau >= X. The select
// stays (it still filters the input rows).
int pushDeadline(Plan& plan);
// PL-T12: a fix / layered merging tau away in the middle merges on (q, v, tau) instead (ANY for
// BOOL, SUM_A for COUNT), and the original merge is applied once after the iteration. Always
// legal; the only correct plan for WAIT and BWD_WINDOW.
int finalOnlyMerge(Plan& plan);

std::string toString(const Plan& plan);

} // namespace creekdb::temporal
