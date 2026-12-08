#include "temporal/plan.h"

#include <functional>
#include <sstream>

#include "creekdb/exception.h"

namespace creekdb::temporal {

void SeedTable::add(int32_t vertex, int64_t time) {
    v.push_back(vertex);
    tau.push_back(time);
    for (auto& p : params) {
        p.resize(v.size(), 0);
    }
}

void SeedTable::setParam(const std::string& name, std::vector<int64_t> values) {
    if (values.size() != v.size()) {
        throw RuntimeException("seed parameter '" + name + "' has " +
                               std::to_string(values.size()) + " values for " +
                               std::to_string(v.size()) + " seeds");
    }
    for (size_t i = 0; i < paramNames.size(); ++i) {
        if (paramNames[i] == name) {
            params[i] = std::move(values);
            return;
        }
    }
    paramNames.push_back(name);
    params.push_back(std::move(values));
}

void SeedTable::setParamAll(const std::string& name, int64_t value) {
    setParam(name, std::vector<int64_t>(v.size(), value));
}

const std::vector<int64_t>* SeedTable::find(const std::string& name) const {
    if (name == "seed_tau") {
        return &tau;
    }
    for (size_t i = 0; i < paramNames.size(); ++i) {
        if (paramNames[i] == name) {
            return &params[i];
        }
    }
    return nullptr;
}

SeedSchema SeedTable::schema() const {
    return SeedSchema{paramNames};
}

bool SeedSchema::has(const std::string& name) const {
    if (name == "seed_v" || name == "seed_tau") {
        return true;
    }
    for (auto& p : params) {
        if (p == name) {
            return true;
        }
    }
    return false;
}

namespace {

bool needsParam(TimeRule rule) {
    return rule == TimeRule::DEADLINE || rule == TimeRule::WAIT || rule == TimeRule::BWD_WINDOW;
}

bool isRowOperand(const Operand& o) {
    return o.kind == Operand::Kind::ROW;
}

bool hasRowParam(const Step& s) {
    auto rowParam = [](const std::optional<Param>& p) {
        return p && (isRowOperand(p->base) || (p->plus && isRowOperand(*p->plus)));
    };
    return rowParam(s.param) || rowParam(s.clip);
}

// Every expand / sample step inside a pipeline, nested iterations included.
void collectSteps(const Pipeline& ops, std::vector<const Step*>& out) {
    for (auto& op : ops) {
        if (auto* e = std::get_if<ExpandOp>(&op.node)) {
            out.push_back(&e->step);
        } else if (auto* s = std::get_if<SampleOp>(&op.node)) {
            out.push_back(&s->step);
        } else if (auto* f = std::get_if<FixOp>(&op.node)) {
            collectSteps(f->body, out);
        } else if (auto* l = std::get_if<LayeredOp>(&op.node)) {
            collectSteps(l->body, out);
        }
    }
}

std::string keysName(uint8_t keys) {
    std::string s = "(";
    auto add = [&](const char* k) {
        if (s.size() > 1) {
            s += ",";
        }
        s += k;
    };
    if (keys & KEY_Q) {
        add("q");
    }
    if (keys & KEY_V) {
        add("v");
    }
    if (keys & KEY_TAU) {
        add("tau");
    }
    return s + ")";
}

const char* aggName(Agg a) {
    switch (a) {
    case Agg::MIN_T:
        return "MIN_T";
    case Agg::MAX_T:
        return "MAX_T";
    case Agg::SUM_A:
        return "SUM_A";
    case Agg::ANY:
        return "ANY";
    case Agg::COUNT:
        return "COUNT";
    }
    return "?";
}

const char* ruleName(TimeRule r) {
    switch (r) {
    case TimeRule::FWD:
        return "FWD";
    case TimeRule::DEADLINE:
        return "DEADLINE";
    case TimeRule::WAIT:
        return "WAIT";
    case TimeRule::BWD:
        return "BWD";
    case TimeRule::BWD_WINDOW:
        return "BWD_WINDOW";
    }
    return "?";
}

class Checker {
public:
    Checker(const Plan& plan, const SeedSchema& schema) : plan{plan}, schema{schema} {}

    std::vector<Violation> run() {
        pipeline(plan.ops, true, nullptr);
        return std::move(violations);
    }

private:
    struct Loop {
        std::vector<const Step*> steps;
        bool bounded; // layered with k
    };

    void add(const char* rule, std::string msg) { violations.push_back({rule, std::move(msg)}); }

    void operand(const Operand& o) {
        if (o.kind == Operand::Kind::QUERY && !schema.has(o.name)) {
            add("PARAM", "per-query parameter '" + o.name + "' is not a column of the seeds");
        }
    }
    void param(const std::optional<Param>& p) {
        if (p) {
            operand(p->base);
            if (p->plus) {
                operand(*p->plus);
            }
        }
    }
    void step(const Step& s) {
        if (needsParam(s.rule) && !s.param) {
            add("PARAM", std::string(ruleName(s.rule)) + " needs its parameter");
        }
        param(s.param);
        param(s.clip);
    }

    // A merge inside an iteration (loop != nullptr), either the loop's own merge or one in the
    // body.
    void midMerge(const MergeSpec& m, const Loop& loop) {
        if (m.keys & KEY_TAU) {
            return;
        }
        const std::string what = "merge" + keysName(m.keys) + " " + aggName(m.agg);
        if (plan.semiring == Semiring::COUNT || m.agg == Agg::SUM_A || m.agg == Agg::COUNT) {
            add("L3", what + " in the middle of an iteration: path counts must keep tau in the "
                             "key until the final merge");
            return;
        }
        if (m.agg == Agg::ANY) {
            add("L2", what + " in the middle of an iteration drops arrival times arbitrarily");
            return;
        }
        const bool wantForward = m.agg == Agg::MIN_T;
        for (auto* s : loop.steps) {
            if (isForwardRule(s->rule) != wantForward) {
                add("L2", what + " with " + ruleName(s->rule) + ": direction reversed (" +
                              (wantForward ? "MIN_T needs forward rules" :
                                             "MAX_T needs backward rules") +
                              ")");
            } else if (!isMonotoneRule(s->rule)) {
                add("L2", what + " with " + ruleName(s->rule) +
                              ": the rule is not monotone, later arrivals can reach more");
            } else if (hasRowParam(*s)) {
                add("L2", what + " with a per-row parameter: rows with different parameters "
                                 "do not dominate each other");
            }
        }
    }

    // Returns whether the output is deduplicated on (q, v, tau).
    bool pipeline(const Pipeline& ops, bool deduped, const Loop* loop) {
        for (auto& op : ops) {
            if (auto* e = std::get_if<ExpandOp>(&op.node)) {
                step(e->step);
                deduped = false;
            } else if (auto* s = std::get_if<SampleOp>(&op.node)) {
                step(s->step);
                if (!deduped) {
                    add("L6", "sample input is not deduplicated on (q, v, tau)");
                }
                if (s->policy == Policy::UNIFORM || s->policy == Policy::UNIFORM_NR ||
                    s->policy == Policy::EXP) {
                    operand(s->rngSeed);
                }
                bool negative = s->k < 0;
                for (auto f : s->fanouts) {
                    negative = negative || f < 0;
                }
                if (negative) {
                    add("PARAM", "sample needs k >= 0");
                }
                deduped = false;
            } else if (auto* m = std::get_if<MergeOp>(&op.node)) {
                mergeCommon(m->spec);
                if (loop) {
                    midMerge(m->spec, *loop);
                }
                deduped = true;
            } else if (auto* sel = std::get_if<SelectOp>(&op.node)) {
                for (auto& c : sel->all) {
                    operand(c.lhs);
                    operand(c.rhs);
                }
            } else if (std::get_if<BindOp>(&op.node)) {
                // Binding a column keeps the rows.
            } else if (auto* f = std::get_if<FixOp>(&op.node)) {
                Loop inner{{}, false};
                collectSteps(f->body, inner.steps);
                mergeCommon(f->merge);
                midMerge(f->merge, inner);
                if (plan.semiring == Semiring::COUNT) {
                    add("L3", "COUNT annotations iterate with layered: fix drops rows whose key "
                              "is already known together with their paths");
                }
                countTermination(inner);
                pipeline(f->body, true, &inner);
                deduped = true;
            } else if (auto* l = std::get_if<LayeredOp>(&op.node)) {
                Loop inner{{}, l->k.has_value()};
                collectSteps(l->body, inner.steps);
                if (l->k) {
                    operand(*l->k);
                }
                if (l->merge) {
                    mergeCommon(*l->merge);
                    midMerge(*l->merge, inner);
                }
                countTermination(inner);
                pipeline(l->body, deduped && l->merge.has_value(), &inner);
                deduped = false;
            }
        }
        return deduped;
    }

    void mergeCommon(const MergeSpec& m) {
        if (!(m.keys & KEY_Q)) {
            add("L1", "merge" + keysName(m.keys) + " lacks q: queries of one batch would mix");
        }
    }

    void countTermination(const Loop& loop) {
        if (plan.semiring != Semiring::COUNT || loop.bounded) {
            return;
        }
        for (auto* s : loop.steps) {
            if (!s->strict) {
                add("L4", "non-strict path counting needs a hop bound k: equal timestamps form "
                          "endless cycles");
                return;
            }
        }
    }

    const Plan& plan;
    const SeedSchema& schema;
    std::vector<Violation> violations;
};

template<typename F>
void forEachLoop(Pipeline& ops, F&& f) {
    for (size_t i = 0; i < ops.size(); ++i) {
        if (auto* fx = std::get_if<FixOp>(&ops[i].node)) {
            forEachLoop(fx->body, f);
        } else if (auto* l = std::get_if<LayeredOp>(&ops[i].node)) {
            forEachLoop(l->body, f);
        }
        f(ops, i);
    }
}

bool bodyDirection(const Pipeline& body, bool& forward, bool& monotone) {
    std::vector<const Step*> steps;
    collectSteps(body, steps);
    if (steps.empty()) {
        return false;
    }
    forward = isForwardRule(steps[0]->rule);
    monotone = true;
    for (auto* s : steps) {
        if (isForwardRule(s->rule) != forward) {
            return false;
        }
        monotone = monotone && isMonotoneRule(s->rule) && !hasRowParam(*s);
    }
    return true;
}

void setClip(Pipeline& body, const Param& clip, bool& ok) {
    for (auto& op : body) {
        Step* s = nullptr;
        if (auto* e = std::get_if<ExpandOp>(&op.node)) {
            s = &e->step;
        } else if (auto* sm = std::get_if<SampleOp>(&op.node)) {
            s = &sm->step;
        } else if (auto* f = std::get_if<FixOp>(&op.node)) {
            setClip(f->body, clip, ok);
        } else if (auto* l = std::get_if<LayeredOp>(&op.node)) {
            setClip(l->body, clip, ok);
        }
        if (s) {
            if (s->clip) {
                ok = false;
            } else {
                s->clip = clip;
            }
        }
    }
}

bool hasClip(const Pipeline& body) {
    std::vector<const Step*> steps;
    collectSteps(body, steps);
    for (auto* s : steps) {
        if (s->clip) {
            return true;
        }
    }
    return false;
}

std::string operandString(const Operand& o) {
    switch (o.kind) {
    case Operand::Kind::CONST:
        return std::to_string(o.value);
    case Operand::Kind::QUERY:
        return "$" + o.name;
    case Operand::Kind::ROW: {
        static const char* names[] = {"q", "v", "tau", "hop", "e", "a", "pv", "ptau", "p1", "p2",
            "p3", "p4", "p5", "p6"};
        return names[static_cast<int>(o.col)];
    }
    }
    return "?";
}

std::string paramString(const Param& p) {
    return operandString(p.base) + (p.plus ? "+" + operandString(*p.plus) : "");
}

std::string stepString(const Step& s) {
    std::string r = std::string(s.dir == PathDirection::OUT ? "OUT" : "IN") + ", " +
                    ruleName(s.rule);
    if (s.param) {
        r += " " + paramString(*s.param);
    }
    if (!s.strict) {
        r += " NONSTRICT";
    }
    if (s.clip) {
        r += std::string(isForwardRule(s.rule) ? " t<=" : " t>=") + paramString(*s.clip);
    }
    return r;
}

void pipelineString(const Pipeline& ops, std::ostringstream& os) {
    bool first = true;
    for (auto& op : ops) {
        if (!first) {
            os << " -> ";
        }
        first = false;
        if (auto* e = std::get_if<ExpandOp>(&op.node)) {
            os << "expand(" << stepString(e->step) << ")";
        } else if (auto* s = std::get_if<SampleOp>(&op.node)) {
            static const char* pol[] = {"LAST", "FIRST", "UNIFORM", "UNIFORM_NR", "EXP"};
            os << "sample(" << stepString(s->step) << ", " << pol[static_cast<int>(s->policy)]
               << "(";
            if (s->fanouts.empty()) {
                os << s->k;
            } else {
                for (size_t i = 0; i < s->fanouts.size(); ++i) {
                    os << (i ? "," : "[") << s->fanouts[i];
                }
                os << "]";
            }
            os << "))";
        } else if (auto* m = std::get_if<MergeOp>(&op.node)) {
            os << "merge" << keysName(m->spec.keys) << aggName(m->spec.agg);
        } else if (auto* sel = std::get_if<SelectOp>(&op.node)) {
            static const char* ops[] = {"=", "<>", "<", "<=", ">", ">="};
            os << "select(";
            for (size_t i = 0; i < sel->all.size(); ++i) {
                os << (i ? " and " : "") << operandString(sel->all[i].lhs) << " "
                   << ops[static_cast<int>(sel->all[i].op)] << " "
                   << operandString(sel->all[i].rhs);
            }
            os << ")";
        } else if (auto* b = std::get_if<BindOp>(&op.node)) {
            os << "bind(" << operandString(Operand::row(b->slot)) << " := "
               << operandString(Operand::row(b->src)) << ")";
        } else if (auto* f = std::get_if<FixOp>(&op.node)) {
            os << "fix(";
            pipelineString(f->body, os);
            os << ", merge" << keysName(f->merge.keys) << aggName(f->merge.agg) << ")";
        } else if (auto* l = std::get_if<LayeredOp>(&op.node)) {
            os << "layered(";
            pipelineString(l->body, os);
            os << ", " << (l->k ? operandString(*l->k) : std::string("until empty"));
            if (l->merge) {
                os << ", merge" << keysName(l->merge->keys) << aggName(l->merge->agg);
            }
            os << ")";
        }
    }
}

} // namespace

std::vector<Violation> checkPlan(const Plan& plan, const SeedSchema& schema) {
    return Checker(plan, schema).run();
}

void requireLegal(const Plan& plan, const SeedSchema& schema) {
    auto violations = checkPlan(plan, schema);
    if (violations.empty()) {
        return;
    }
    std::string msg = "illegal temporal plan " + toString(plan) + ":";
    for (auto& v : violations) {
        msg += " [" + v.rule + "] " + v.message + ";";
    }
    throw PlannerException(msg);
}

std::vector<std::string> mergedExpansionLegal(const Plan& plan) {
    std::vector<std::string> why;
    if (plan.semiring != Semiring::BOOL) {
        why.push_back("L3: path counts are per path, a row cannot stand for several queries");
    }
    const FixOp* fixOp = nullptr;
    if (plan.ops.empty() || !(fixOp = std::get_if<FixOp>(&plan.ops[0].node))) {
        why.push_back("no fix at the start of the plan: hop bounds break the dominance of (tau, hi)");
        return why;
    }
    if (fixOp->merge.keys != (KEY_Q | KEY_V) || fixOp->merge.agg != Agg::MIN_T) {
        why.push_back("the iteration must keep one earliest time per (q, v)");
    }
    if (fixOp->body.size() != 1 || !std::holds_alternative<ExpandOp>(fixOp->body[0].node)) {
        why.push_back("the body of the iteration must be one expand");
    } else {
        const auto& step = std::get<ExpandOp>(fixOp->body[0].node).step;
        if (step.rule != TimeRule::FWD && step.rule != TimeRule::DEADLINE) {
            why.push_back("the rule must be FWD or DEADLINE: under the others a later start takes edges an earlier start may not");
        }
    }
    bool counted = false;
    for (size_t i = 1; i < plan.ops.size(); ++i) {
        const auto& node = plan.ops[i].node;
        if (const auto* s = std::get_if<SelectOp>(&node)) {
            for (const auto& c : s->all) {
                const bool onVertex = c.lhs.kind == Operand::Kind::ROW && c.lhs.col == Col::V;
                if (!onVertex || counted) {
                    why.push_back("only filters on the vertex before the count");
                }
            }
        } else if (const auto* m = std::get_if<MergeOp>(&node); m && m->spec.keys == KEY_Q && m->spec.agg == Agg::COUNT && !counted) {
            counted = true;
        } else {
            why.push_back("after the iteration only filters on the vertex and merge[q, COUNT]");
        }
    }
    if (!counted) {
        why.push_back("the plan must end in merge[q, COUNT]");
    }
    return why;
}

void requireMergedExpansion(const Plan& plan) {
    const auto why = mergedExpansionLegal(plan);
    if (why.empty()) {
        return;
    }
    std::string msg = "PL-T13: merged expansions are not legal for " + toString(plan) + ":";
    for (const auto& w : why) {
        msg += " " + w + ";";
    }
    throw PlannerException(msg);
}

int insertSampleDedupe(Plan& plan) {
    int changed = 0;
    // Mirrors the dedupe tracking of the checker.
    std::function<bool(Pipeline&, bool)> walk = [&](Pipeline& ops, bool deduped) {
        for (size_t i = 0; i < ops.size(); ++i) {
            auto& node = ops[i].node;
            if (std::get_if<SampleOp>(&node)) {
                if (!deduped) {
                    ops.insert(ops.begin() + static_cast<std::ptrdiff_t>(i),
                        merge(KEY_Q | KEY_V | KEY_TAU, Agg::ANY));
                    ++changed;
                    ++i;
                }
                deduped = false;
            } else if (std::get_if<ExpandOp>(&node)) {
                deduped = false;
            } else if (std::get_if<MergeOp>(&node)) {
                deduped = true;
            } else if (auto* f = std::get_if<FixOp>(&node)) {
                walk(f->body, true);
                deduped = true;
            } else if (auto* l = std::get_if<LayeredOp>(&node)) {
                walk(l->body, deduped && l->merge.has_value());
                deduped = false;
            }
        }
        return deduped;
    };
    walk(plan.ops, true);
    return changed;
}

int earlyMerge(Plan& plan) {
    if (plan.semiring != Semiring::BOOL) {
        return 0;
    }
    int changed = 0;
    auto rewrite = [&](MergeSpec& m, const Pipeline& body) {
        bool forward = false, monotone = false;
        if (m.keys == (KEY_Q | KEY_V | KEY_TAU) && m.agg == Agg::ANY &&
            bodyDirection(body, forward, monotone) && monotone) {
            m = MergeSpec{KEY_Q | KEY_V, forward ? Agg::MIN_T : Agg::MAX_T};
            ++changed;
        }
    };
    forEachLoop(plan.ops, [&](Pipeline& ops, size_t i) {
        if (auto* f = std::get_if<FixOp>(&ops[i].node)) {
            rewrite(f->merge, f->body);
        } else if (auto* l = std::get_if<LayeredOp>(&ops[i].node); l && l->merge) {
            rewrite(*l->merge, l->body);
        }
    });
    return changed;
}

int pushDeadline(Plan& plan) {
    int changed = 0;
    forEachLoop(plan.ops, [&](Pipeline& ops, size_t i) {
        if (i + 1 >= ops.size()) {
            return;
        }
        Pipeline* body = nullptr;
        if (auto* f = std::get_if<FixOp>(&ops[i].node)) {
            body = &f->body;
        } else if (auto* l = std::get_if<LayeredOp>(&ops[i].node)) {
            body = &l->body;
        }
        auto* sel = std::get_if<SelectOp>(&ops[i + 1].node);
        bool forward = false, monotone = false;
        if (!body || !sel || hasClip(*body) || !bodyDirection(*body, forward, monotone)) {
            return;
        }
        for (auto& c : sel->all) {
            if (c.lhs.kind != Operand::Kind::ROW || c.lhs.col != Col::TAU ||
                c.rhs.kind == Operand::Kind::ROW) {
                continue;
            }
            std::optional<Param> clip;
            if (forward && (c.op == CmpOp::LE || c.op == CmpOp::LT)) {
                clip = Param{c.rhs, c.op == CmpOp::LT ? std::optional{Operand::constant(-1)} :
                                                         std::nullopt};
            } else if (!forward && (c.op == CmpOp::GE || c.op == CmpOp::GT)) {
                clip = Param{c.rhs, c.op == CmpOp::GT ? std::optional{Operand::constant(1)} :
                                                         std::nullopt};
            }
            if (clip) {
                bool ok = true;
                setClip(*body, *clip, ok);
                changed += ok;
                return;
            }
        }
    });
    return changed;
}

int finalOnlyMerge(Plan& plan) {
    int changed = 0;
    const Agg midAgg = plan.semiring == Semiring::COUNT ? Agg::SUM_A : Agg::ANY;
    std::function<void(Pipeline&, bool)> walk = [&](Pipeline& ops, bool inLoop) {
        for (size_t i = 0; i < ops.size(); ++i) {
            auto& node = ops[i].node;
            std::optional<MergeSpec> after;
            if (auto* m = std::get_if<MergeOp>(&node)) {
                if (inLoop && !(m->spec.keys & KEY_TAU)) {
                    m->spec = MergeSpec{static_cast<uint8_t>(m->spec.keys | KEY_TAU), midAgg};
                    ++changed;
                }
            } else if (auto* f = std::get_if<FixOp>(&node)) {
                walk(f->body, true);
                if (!(f->merge.keys & KEY_TAU)) {
                    after = f->merge;
                    f->merge = MergeSpec{static_cast<uint8_t>(f->merge.keys | KEY_TAU), midAgg};
                }
            } else if (auto* l = std::get_if<LayeredOp>(&node)) {
                walk(l->body, true);
                if (l->merge && !(l->merge->keys & KEY_TAU)) {
                    after = *l->merge;
                    l->merge = MergeSpec{static_cast<uint8_t>(l->merge->keys | KEY_TAU), midAgg};
                }
            }
            if (after) {
                ops.insert(ops.begin() + static_cast<std::ptrdiff_t>(i) + 1, Op{MergeOp{*after}});
                ++changed;
                ++i;
            }
        }
    };
    walk(plan.ops, false);
    return changed;
}

std::string toString(const Plan& plan) {
    std::ostringstream os;
    os << (plan.semiring == Semiring::COUNT ? "[COUNT] " : "") << "seed";
    if (!plan.ops.empty()) {
        os << " -> ";
        pipelineString(plan.ops, os);
    }
    return os.str();
}

} // namespace creekdb::temporal
