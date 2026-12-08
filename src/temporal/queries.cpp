#include "temporal/queries.h"

namespace creekdb::temporal {

namespace {

Operand row(Col c) {
    return Operand::row(c);
}
Operand query(const char* name) {
    return Operand::query(name);
}

const char* paramColumn(TimeRule rule) {
    switch (rule) {
    case TimeRule::DEADLINE:
        return "deadline";
    case TimeRule::WAIT:
        return "delta";
    case TimeRule::BWD_WINDOW:
        return "window";
    default:
        return nullptr;
    }
}

} // namespace

Step queryStep(TimeRule rule, PathDirection dir, bool strict) {
    Step s;
    s.dir = dir;
    s.rule = rule;
    s.strict = strict;
    if (auto* name = paramColumn(rule)) {
        s.param = Param::query(name);
    }
    return s;
}

Plan planKHop(TimeRule rule, PathDirection dir, int32_t k, bool strict) {
    const MergeSpec m{KEY_Q | KEY_V, isForwardRule(rule) ? Agg::MIN_T : Agg::MAX_T};
    Plan p;
    p.ops = {layered({expand(queryStep(rule, dir, strict))}, m, Operand::constant(k)),
        Op{MergeOp{m}}};
    return p;
}

Plan planReach(TimeRule rule, PathDirection dir, bool strict, int32_t maxIter) {
    const MergeSpec m{KEY_Q | KEY_V, isForwardRule(rule) ? Agg::MIN_T : Agg::MAX_T};
    Plan p;
    p.ops = {fix({expand(queryStep(rule, dir, strict))}, m, maxIter)};
    return p;
}

Plan planReachWait(TimeRule rule, PathDirection dir, bool strict, int32_t maxIter) {
    Plan p;
    p.ops = {fix({expand(queryStep(rule, dir, strict))}, MergeSpec{KEY_Q | KEY_V | KEY_TAU, Agg::ANY},
                 maxIter),
        merge(KEY_Q | KEY_V, isForwardRule(rule) ? Agg::MIN_T : Agg::MAX_T)};
    return p;
}

Plan planCycle(int32_t k, bool strict) {
    Plan p;
    p.ops = {layered({expand(queryStep(TimeRule::DEADLINE, PathDirection::OUT, strict))},
                 MergeSpec{KEY_Q | KEY_V, Agg::MIN_T}, Operand::constant(k)),
        select({cmp(row(Col::V), CmpOp::EQ, query("seed_v")),
            cmp(row(Col::HOP), CmpOp::GT, Operand::constant(0))}),
        merge(KEY_Q, Agg::MIN_T)};
    return p;
}

Plan planSampleRecent(const std::vector<int32_t>& fanouts, PathDirection dir, TimeRule rule,
    bool strict, Policy policy) {
    Plan p;
    p.ops = {layered({sampleFanouts(queryStep(rule, dir, strict), policy, fanouts)}, std::nullopt,
                 Operand::constant(static_cast<int64_t>(fanouts.size()))),
        select({cmp(row(Col::HOP), CmpOp::GT, Operand::constant(0))})};
    insertSampleDedupe(p); // PL-T5: merge[(q, v, tau), ANY] in front of the sample (L6)
    return p;
}

Plan planWalk(int32_t length, TimeRule rule, PathDirection dir, bool strict) {
    Plan p;
    p.ops = {layered({sample(queryStep(rule, dir, strict), Policy::UNIFORM, 1)}, std::nullopt,
                 Operand::constant(length)),
        select({cmp(row(Col::HOP), CmpOp::GT, Operand::constant(0))})};
    insertSampleDedupe(p); // PL-T5
    return p;
}

Plan planReachSeries(PathDirection dir, bool strict) {
    Plan p = planReach(TimeRule::DEADLINE, dir, strict);
    p.ops.push_back(select({cmp(row(Col::V), CmpOp::NE, query("seed_v"))}));
    p.ops.push_back(merge(KEY_Q, Agg::COUNT));
    return p;
}

SeedTable seriesSeeds(int32_t v, const std::vector<int64_t>& times, int64_t window) {
    SeedTable s;
    std::vector<int64_t> deadline;
    for (auto h : times) {
        s.add(v, h);
        deadline.push_back(saturatingAdd(h, window));
    }
    s.setParam("deadline", std::move(deadline));
    return s;
}

Plan planCountPaths(TimeRule rule, PathDirection dir, int32_t k, bool strict) {
    Plan p;
    p.semiring = Semiring::COUNT;
    p.ops = {layered({expand(queryStep(rule, dir, strict))},
                 MergeSpec{KEY_Q | KEY_V | KEY_TAU, Agg::SUM_A},
                 k >= 0 ? std::optional{Operand::constant(k)} : std::nullopt),
        select({cmp(row(Col::HOP), CmpOp::GT, Operand::constant(0))}),
        merge(KEY_Q | KEY_V, Agg::SUM_A)};
    return p;
}

Plan planTriangles() {
    Step first = queryStep(TimeRule::FWD, PathDirection::OUT);
    Step next = queryStep(TimeRule::DEADLINE, PathDirection::OUT);
    next.param = Param{row(Col::SLOT0), query("delta")};
    Plan p;
    p.ops = {expand(first), bind(Col::SLOT0, Col::TAU), bind(Col::SLOT1, Col::V),
        bind(Col::SLOT4, Col::E), expand(next), bind(Col::SLOT2, Col::V),
        bind(Col::SLOT3, Col::TAU), bind(Col::SLOT5, Col::E), expand(next),
        select({cmp(row(Col::V), CmpOp::EQ, query("seed_v"))})};
    return p;
}

Plan planAsOf(PathDirection dir) {
    Plan p;
    p.ops = {expand(queryStep(TimeRule::BWD_WINDOW, dir))};
    return p;
}

} // namespace creekdb::temporal
