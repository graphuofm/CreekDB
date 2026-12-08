#include "frontier_reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

#include "creekdb/exception.h"
#include "temporal/counter_rng.h"

namespace creekdb::temporal::reference {

int64_t FrontierRow::get(Col c) const {
    switch (c) {
    case Col::Q:
        return q;
    case Col::V:
        return v;
    case Col::TAU:
        return tau;
    case Col::HOP:
        return hop;
    case Col::E:
        return e;
    case Col::A:
        return a;
    case Col::PV:
        return pv;
    case Col::PTAU:
        return ptau;
    default:
        return slot[static_cast<int>(c) - static_cast<int>(Col::SLOT0)];
    }
}

void FrontierRow::set(Col c, int64_t value) {
    switch (c) {
    case Col::Q:
        q = static_cast<int32_t>(value);
        break;
    case Col::V:
        v = static_cast<int32_t>(value);
        break;
    case Col::TAU:
        tau = value;
        break;
    case Col::HOP:
        hop = static_cast<int32_t>(value);
        break;
    case Col::E:
        e = value;
        break;
    case Col::A:
        a = value;
        break;
    case Col::PV:
        pv = static_cast<int32_t>(value);
        break;
    case Col::PTAU:
        ptau = value;
        break;
    default:
        slot[static_cast<int>(c) - static_cast<int>(Col::SLOT0)] = value;
    }
}

std::string toString(const FrontierRow& r) {
    return "(q=" + std::to_string(r.q) + " v=" + std::to_string(r.v) +
           " tau=" + std::to_string(r.tau) + " hop=" + std::to_string(r.hop) +
           " e=" + std::to_string(r.e) + " a=" + std::to_string(r.a) +
           " pv=" + std::to_string(r.pv) + " ptau=" + std::to_string(r.ptau) + ")";
}

SegmentIndex::SegmentIndex(const TemporalGraph& g)
    : n{g.numVertices}, m{static_cast<int64_t>(g.edges.size())}, out(g.numVertices),
      in(g.numVertices) {
    for (int32_t v = 0; v < n; ++v) {
        out[v] = g.segment(v, PathDirection::OUT);
        in[v] = g.segment(v, PathDirection::IN);
    }
}

namespace {

int64_t operandValue(const Operand& o, const FrontierRow& r, const SeedTable& seeds) {
    switch (o.kind) {
    case Operand::Kind::CONST:
        return o.value;
    case Operand::Kind::ROW:
        return r.get(o.col);
    case Operand::Kind::QUERY:
        if (o.name == "seed_v") {
            return seeds.v[r.q];
        }
        if (auto* col = seeds.find(o.name)) {
            return (*col)[r.q];
        }
        throw RuntimeException("missing per-query parameter " + o.name);
    }
    return 0;
}

int64_t paramValue(const Param& p, const FrontierRow& r, const SeedTable& seeds) {
    const int64_t base = operandValue(p.base, r, seeds);
    return p.plus ? saturatingAdd(base, operandValue(*p.plus, r, seeds)) : base;
}

TimeWindow stepWindow(const Step& s, const FrontierRow& r, const SeedTable& seeds) {
    const int64_t param = s.param ? paramValue(*s.param, r, seeds) : 0;
    TimeWindow w = timeRuleWindow(s.rule, s.strict, param, r.tau);
    if (s.clip) {
        const int64_t c = paramValue(*s.clip, r, seeds);
        if (isForwardRule(s.rule)) {
            w.hi = std::min(w.hi, c);
        } else {
            w.lo = std::max(w.lo, c);
        }
    }
    return w;
}

std::vector<TemporalEdge> candidates(const Step& s, const FrontierRow& r, const SegmentIndex& g,
    const SeedTable& seeds) {
    std::vector<TemporalEdge> c;
    const TimeWindow w = stepWindow(s, r, seeds);
    if (isEmptyWindow(w)) {
        return c;
    }
    for (auto& e : g.segment(r.v, s.dir)) {
        if (w.lo <= e.t && e.t <= w.hi) {
            c.push_back(e);
        }
    }
    return c;
}

FrontierRow child(const FrontierRow& r, const TemporalEdge& e, PathDirection dir) {
    FrontierRow c = r;
    c.v = TemporalGraph::to(e, dir);
    c.tau = e.t;
    c.hop = r.hop + 1;
    c.e = e.eid;
    c.pv = r.v;
    c.ptau = r.tau;
    return c;
}

bool compare(int64_t l, CmpOp op, int64_t r) {
    switch (op) {
    case CmpOp::EQ:
        return l == r;
    case CmpOp::NE:
        return l != r;
    case CmpOp::LT:
        return l < r;
    case CmpOp::LE:
        return l <= r;
    case CmpOp::GT:
        return l > r;
    case CmpOp::GE:
        return l >= r;
    }
    return false;
}

using Key = std::tuple<int32_t, int32_t, int64_t>;

Key keyOf(const FrontierRow& r, uint8_t keys) {
    return Key{r.q, (keys & KEY_V) ? r.v : 0, (keys & KEY_TAU) ? r.tau : 0};
}

// Order within a group: the representative comes first.
bool groupBefore(const FrontierRow& x, const FrontierRow& y, Agg agg) {
    switch (agg) {
    case Agg::MIN_T:
        return std::tie(x.tau, x.hop, x.e) < std::tie(y.tau, y.hop, y.e);
    case Agg::MAX_T:
        if (x.tau != y.tau) {
            return x.tau > y.tau;
        }
        return std::tie(x.hop, x.e) < std::tie(y.hop, y.e);
    default:
        return std::tie(x.hop, x.e) < std::tie(y.hop, y.e);
    }
}

bool dominated(const FrontierRow& r, const std::map<Key, FrontierRow>& a, const MergeSpec& m) {
    auto it = a.find(keyOf(r, m.keys));
    if (it == a.end()) {
        return false;
    }
    if (!(m.keys & KEY_TAU)) {
        if (m.agg == Agg::MIN_T) {
            return it->second.tau <= r.tau;
        }
        if (m.agg == Agg::MAX_T) {
            return it->second.tau >= r.tau;
        }
    }
    return true;
}

class Executor {
public:
    Executor(const SegmentIndex& g, const SeedTable& seeds, ExecStats& stats)
        : g{g}, seeds{seeds}, stats{stats} {}

    std::vector<FrontierRow> pipeline(const Pipeline& ops, std::vector<FrontierRow> f) {
        for (auto& op : ops) {
            f = apply(op, std::move(f));
        }
        return f;
    }

private:
    std::vector<FrontierRow> apply(const Op& op, std::vector<FrontierRow> f) {
        if (auto* e = std::get_if<ExpandOp>(&op.node)) {
            return referenceExpand(f, *e, g, seeds);
        }
        if (auto* s = std::get_if<SampleOp>(&op.node)) {
            return referenceSample(f, *s, g, seeds);
        }
        if (auto* sel = std::get_if<SelectOp>(&op.node)) {
            return referenceSelect(f, *sel, seeds);
        }
        if (auto* m = std::get_if<MergeOp>(&op.node)) {
            return mergeRows(f, m->spec);
        }
        if (auto* b = std::get_if<BindOp>(&op.node)) {
            for (auto& r : f) {
                r.set(b->slot, r.get(b->src));
            }
            return f;
        }
        if (auto* fx = std::get_if<FixOp>(&op.node)) {
            return fix(*fx, std::move(f));
        }
        return layered(std::get<LayeredOp>(op.node), std::move(f));
    }

    std::vector<FrontierRow> mergeRows(const std::vector<FrontierRow>& f, const MergeSpec& m) {
        bool sat = false;
        auto out = referenceMerge(f, m, &sat);
        stats.saturated = stats.saturated || sat;
        return out;
    }

    void markActive(const std::vector<FrontierRow>& f, int32_t iteration) {
        for (auto& r : f) {
            stats.lastActive[r.q] = iteration;
        }
    }

    std::vector<FrontierRow> fix(const FixOp& op, std::vector<FrontierRow> f0) {
        const int32_t maxIter = op.maxIter > 0 ? op.maxIter :
                                (op.merge.keys & KEY_TAU) ?
                                                 static_cast<int32_t>(g.numEdges()) + 1 :
                                                 std::max(g.numVertices(), 1);
        auto a = mergeRows(f0, op.merge);
        auto delta = a;
        stats.terminated = true;
        std::fill(stats.lastActive.begin(), stats.lastActive.end(), 0);
        int32_t i = 0;
        for (i = 1; i <= maxIter; ++i) {
            auto n = mergeRows(pipeline(op.body, delta), op.merge);
            std::map<Key, FrontierRow> index;
            for (auto& r : a) {
                index.emplace(keyOf(r, op.merge.keys), r);
            }
            delta.clear();
            for (auto& r : n) {
                if (!dominated(r, index, op.merge)) {
                    delta.push_back(r);
                }
            }
            if (delta.empty()) {
                break;
            }
            markActive(delta, i);
            a.insert(a.end(), delta.begin(), delta.end());
            a = mergeRows(a, op.merge);
        }
        if (i > maxIter) {
            stats.terminated = false;
            i = maxIter;
        }
        stats.iterations = i;
        return a;
    }

    std::vector<FrontierRow> layered(const LayeredOp& op, std::vector<FrontierRow> f) {
        const int32_t maxIter =
            op.maxIter > 0 ? op.maxIter : 4 * g.numVertices() + 64;
        std::vector<FrontierRow> out = f;
        stats.terminated = true;
        std::fill(stats.lastActive.begin(), stats.lastActive.end(), 0);
        int32_t i = 1;
        for (;; ++i) {
            if (op.k) {
                std::vector<FrontierRow> live;
                for (auto& r : f) {
                    if (operandValue(*op.k, r, seeds) >= i) {
                        live.push_back(r);
                    }
                }
                f = std::move(live);
            }
            if (f.empty()) {
                break;
            }
            if (i > maxIter) {
                stats.terminated = false;
                break;
            }
            f = pipeline(op.body, std::move(f));
            if (op.merge) {
                f = mergeRows(f, *op.merge);
            }
            markActive(f, i);
            out.insert(out.end(), f.begin(), f.end());
        }
        stats.iterations = i - 1;
        return out;
    }

    const SegmentIndex& g;
    const SeedTable& seeds;
    ExecStats& stats;
};

} // namespace

std::vector<FrontierRow> seedRows(const SeedTable& seeds) {
    std::vector<FrontierRow> rows;
    for (size_t q = 0; q < seeds.size(); ++q) {
        FrontierRow r;
        r.q = static_cast<int32_t>(q);
        r.v = seeds.v[q];
        r.tau = seeds.tau[q];
        rows.push_back(r);
    }
    return rows;
}

std::vector<FrontierRow> referenceExpand(const std::vector<FrontierRow>& in, const ExpandOp& op,
    const SegmentIndex& g, const SeedTable& seeds) {
    std::vector<FrontierRow> out;
    for (auto& r : in) {
        for (auto& e : candidates(op.step, r, g, seeds)) {
            out.push_back(child(r, e, op.step.dir));
            if (op.costSlot) {
                const int64_t bits = r.get(*op.costSlot);
                double cost = 0;
                std::memcpy(&cost, &bits, sizeof(cost));
                cost += static_cast<double>(static_cast<float>(e.w));
                int64_t sum = 0;
                std::memcpy(&sum, &cost, sizeof(sum));
                out.back().set(*op.costSlot, sum);
            }
        }
    }
    return out;
}

std::vector<FrontierRow> referenceSample(const std::vector<FrontierRow>& in, const SampleOp& op,
    const SegmentIndex& g, const SeedTable& seeds) {
    std::vector<FrontierRow> out;
    for (auto& r : in) {
        const auto c = candidates(op.step, r, g, seeds);
        const uint64_t n = c.size();
        const int32_t draws = op.fanouts.empty() ? op.k :
                              r.hop < static_cast<int32_t>(op.fanouts.size()) ?
                                                   op.fanouts[r.hop] :
                                                   0;
        if (n == 0 || draws <= 0) {
            continue;
        }
        if (n >= (uint64_t{1} << 32)) {
            throw RuntimeException("sample: more than 2^32 candidate edges (EC-11)");
        }
        const uint64_t k = static_cast<uint64_t>(draws);
        auto key = [&](int64_t j) {
            return sampleKey(operandValue(op.rngSeed, r, seeds), r.q, r.hop, r.v, r.tau, j);
        };
        switch (op.policy) {
        case Policy::LAST:
            for (uint64_t i = n - std::min(k, n); i < n; ++i) {
                out.push_back(child(r, c[i], op.step.dir));
            }
            break;
        case Policy::FIRST:
            for (uint64_t i = 0; i < std::min(k, n); ++i) {
                out.push_back(child(r, c[i], op.step.dir));
            }
            break;
        case Policy::UNIFORM:
            for (uint64_t j = 0; j < k; ++j) {
                out.push_back(child(r, c[pick(key(j), static_cast<uint32_t>(n))], op.step.dir));
            }
            break;
        case Policy::UNIFORM_NR: {
            // Floyd's algorithm: draw i uses key j = i and picks from [0, n - k + i].
            std::set<uint64_t> chosen;
            if (k >= n) {
                for (uint64_t i = 0; i < n; ++i) {
                    chosen.insert(i);
                }
            } else {
                for (uint64_t i = 0; i < k; ++i) {
                    const uint64_t top = n - k + i;
                    const uint64_t x = pick(key(static_cast<int64_t>(i)),
                        static_cast<uint32_t>(top + 1));
                    chosen.insert(chosen.contains(x) ? top : x);
                }
            }
            for (auto i : chosen) {
                out.push_back(child(r, c[i], op.step.dir));
            }
            break;
        }
        case Policy::EXP: {
            // Weight of candidate i: exp(-lambda * |t_i - tau|), taken relative to the nearest
            // candidate (the same distribution) with exact integer distances, so that the weights
            // do not all underflow to 0 when the distances are large (review W5: microsecond
            // times, tau = -infinity). Draw j: the first i whose prefix weight exceeds u_j * total,
            // u_j = uniform01(key(j)).
            const auto distance = [&](uint64_t i) {
                const int64_t t = c[i].t, tau = r.tau;
                return t >= tau ? static_cast<uint64_t>(t) - static_cast<uint64_t>(tau)
                                : static_cast<uint64_t>(tau) - static_cast<uint64_t>(t);
            };
            uint64_t nearest = distance(0);
            for (uint64_t i = 1; i < n; ++i) {
                nearest = std::min(nearest, distance(i));
            }
            std::vector<double> prefix(n);
            double total = 0;
            for (uint64_t i = 0; i < n; ++i) {
                total += std::exp(-op.lambda * static_cast<double>(distance(i) - nearest));
                prefix[i] = total;
            }
            for (uint64_t j = 0; j < k; ++j) {
                const double u = uniform01(key(static_cast<int64_t>(j))) * total;
                uint64_t i = std::upper_bound(prefix.begin(), prefix.end(), u) - prefix.begin();
                out.push_back(child(r, c[std::min(i, n - 1)], op.step.dir));
            }
            break;
        }
        }
    }
    return out;
}

std::vector<FrontierRow> referenceSelect(const std::vector<FrontierRow>& in, const SelectOp& op,
    const SeedTable& seeds) {
    std::vector<FrontierRow> out;
    for (auto& r : in) {
        bool keep = true;
        for (auto& c : op.all) {
            keep = keep && compare(operandValue(c.lhs, r, seeds), c.op,
                               operandValue(c.rhs, r, seeds));
        }
        if (keep) {
            out.push_back(r);
        }
    }
    return out;
}

std::vector<FrontierRow> referenceMerge(const std::vector<FrontierRow>& in, const MergeSpec& spec,
    bool* saturated) {
    std::vector<FrontierRow> rows = in;
    std::stable_sort(rows.begin(), rows.end(), [&](const FrontierRow& x, const FrontierRow& y) {
        const auto kx = keyOf(x, spec.keys), ky = keyOf(y, spec.keys);
        if (kx != ky) {
            return kx < ky;
        }
        return groupBefore(x, y, spec.agg);
    });
    std::vector<FrontierRow> out;
    for (size_t i = 0; i < rows.size();) {
        size_t j = i;
        int64_t sum = 0;
        while (j < rows.size() && keyOf(rows[j], spec.keys) == keyOf(rows[i], spec.keys)) {
            if (sum > INT64_MAX - rows[j].a) {
                sum = INT64_MAX;
                if (saturated) {
                    *saturated = true;
                }
            } else {
                sum += rows[j].a;
            }
            ++j;
        }
        FrontierRow r = rows[i];
        if (spec.agg == Agg::SUM_A) {
            r.a = sum;
        } else if (spec.agg == Agg::COUNT) {
            r.a = static_cast<int64_t>(j - i);
        }
        out.push_back(r);
        i = j;
    }
    return out;
}

std::vector<FrontierRow> runReference(const Plan& plan, const SegmentIndex& g,
    const SeedTable& seeds, ExecStats* stats, bool check) {
    if (check) {
        requireLegal(plan, seeds.schema());
    }
    for (size_t q = 0; q < seeds.size(); ++q) {
        if (seeds.v[q] < 0 || seeds.v[q] >= g.numVertices()) {
            throw RuntimeException("seed " + std::to_string(q) + ": vertex " +
                                   std::to_string(seeds.v[q]) + " does not exist");
        }
    }
    ExecStats local;
    ExecStats& s = stats ? *stats : local;
    s = ExecStats{};
    s.lastActive.assign(seeds.size(), 0);
    return Executor(g, seeds, s).pipeline(plan.ops, seedRows(seeds));
}

} // namespace creekdb::temporal::reference
